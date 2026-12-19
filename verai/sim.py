"""Simulate a Verilog design against a testbench using iverilog/vvp."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TIMEOUT = 30  # seconds
MAX_OUTPUT_BYTES = 64 * 1024  # 64 KB per stream — prevents $display loops from OOM

# VerilogEval testbenches reference $dumpfile/$dumpvars which confuse iverilog
# because tb_mismatch wire is forward-referenced. Strip these lines — they
# only write VCD waveforms and don't affect pass/fail output.
_DUMP_RE = re.compile(r"\$dump(?:file|vars)\b[^;]*;", re.DOTALL)


@dataclass
class SimResult:
    compiled: bool
    passed: bool
    mismatch_count: int
    timed_out: bool
    stderr: str
    stdout: str = ""
    compile_stderr: str = ""

    @property
    def error_summary(self) -> str:
        if self.timed_out:
            return "timed_out"
        if not self.compiled:
            return f"compile_error: {self.compile_stderr[:200]}"
        if not self.passed:
            return f"sim_failed: {self.mismatch_count} mismatches"
        return "pass"


def _kill_pgroup(proc: subprocess.Popen) -> None:
    """Kill the entire process group of proc, ignoring errors if already gone."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass


def _run_capped(
    cmd: list[str],
    timeout: float,
    max_output: int = MAX_OUTPUT_BYTES,
) -> subprocess.CompletedProcess:
    """
    Run cmd in a new session (new process group), cap stdout/stderr at
    max_output bytes each, and kill the entire process group on timeout.
    This ensures no zombie iverilog/vvp processes survive a timeout.
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )

    stdout_buf: list[bytes] = []
    stderr_buf: list[bytes] = []

    def _drain(pipe, buf: list[bytes]) -> None:
        total = 0
        while True:
            chunk = pipe.read(4096)
            if not chunk:
                break
            if total < max_output:
                take = min(len(chunk), max_output - total)
                buf.append(chunk[:take])
                total += take
            # always drain to avoid blocking the subprocess on a full pipe

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_buf), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_buf), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_pgroup(proc)
    finally:
        t_out.join(timeout=2)
        t_err.join(timeout=2)

    if timed_out:
        raise subprocess.TimeoutExpired(cmd, timeout)

    return subprocess.CompletedProcess(
        cmd,
        proc.returncode,
        stdout=b"".join(stdout_buf).decode("utf-8", errors="replace"),
        stderr=b"".join(stderr_buf).decode("utf-8", errors="replace"),
    )


def simulate(
    design_src: str,
    testbench_src: str,
    timeout: float = DEFAULT_TIMEOUT,
    extra_defines: list[str] | None = None,
    reference_src: str | None = None,
) -> SimResult:
    """
    Compile design_src + testbench_src with iverilog (-g2012) and run with vvp.

    VerilogEval convention: testbench instantiates TopModule (design under test)
    and RefModule (golden reference). Pass reference_src when the testbench needs
    the RefModule to compile; design_src must define TopModule.

    For simple testbenches that don't use RefModule/TopModule, design_src may
    contain any module name and the testbench just needs to match.

    Pass/fail detection:
    1. Explicit PASS keyword in stdout
    2. "Mismatches: 0" (VerilogEval format)
    3. FAIL / MISMATCH / ERROR keywords → fail
    4. Return-code fallback
    """
    with tempfile.TemporaryDirectory(prefix="verai_sim_") as tmpdir:
        tmp = Path(tmpdir)
        design_file = tmp / "design.v"
        tb_file = tmp / "testbench.v"
        out_bin = tmp / "sim.vvp"

        design_file.write_text(design_src)
        tb_stripped = _DUMP_RE.sub("/* dump removed */", testbench_src)
        tb_file.write_text(tb_stripped)

        compile_cmd = ["iverilog", "-g2012", "-o", str(out_bin)]
        for d in extra_defines or []:
            compile_cmd += ["-D", d]

        # Order: design first so RefModule is available when testbench elaborates
        source_files = [str(design_file)]
        if reference_src is not None:
            ref_file = tmp / "reference.v"
            ref_file.write_text(reference_src)
            source_files.append(str(ref_file))
        source_files.append(str(tb_file))
        compile_cmd += source_files

        try:
            cp = _run_capped(compile_cmd, timeout=timeout)
        except subprocess.TimeoutExpired:
            return SimResult(
                compiled=False,
                passed=False,
                mismatch_count=0,
                timed_out=True,
                stderr="iverilog compile timed out",
            )

        if cp.returncode != 0:
            return SimResult(
                compiled=False,
                passed=False,
                mismatch_count=0,
                timed_out=False,
                stderr=cp.stderr,
                compile_stderr=cp.stderr,
            )

        try:
            sp = _run_capped(["vvp", str(out_bin)], timeout=timeout)
        except subprocess.TimeoutExpired:
            return SimResult(
                compiled=True,
                passed=False,
                mismatch_count=0,
                timed_out=True,
                stderr="vvp simulation timed out",
            )

        stdout = sp.stdout
        stderr = sp.stderr
        mismatch_count = _count_mismatches(stdout + stderr)
        passed = _check_passed(stdout, stderr, sp.returncode)

        return SimResult(
            compiled=True,
            passed=passed,
            mismatch_count=mismatch_count,
            timed_out=False,
            stderr=stderr,
            stdout=stdout,
        )


def simulate_verilogeval(
    top_module_src: str,
    testbench_src: str,
    reference_src: str,
    timeout: float = DEFAULT_TIMEOUT,
) -> SimResult:
    """
    Convenience wrapper for VerilogEval-style testbenches.

    top_module_src must define 'TopModule'.
    reference_src must define 'RefModule'.
    testbench instantiates both.
    """
    return simulate(
        design_src=top_module_src,
        testbench_src=testbench_src,
        timeout=timeout,
        reference_src=reference_src,
    )


def make_top_module(src: str) -> str:
    """Rename the first 'module <name>' to 'module TopModule' in src."""
    return re.sub(r"\bmodule\s+\w+\b", "module TopModule", src, count=1)


def _count_mismatches(text: str) -> int:
    # VerilogEval format: "Mismatches: N in M samples"
    m = re.search(r"Mismatches:\s*(\d+)", text)
    if m:
        return int(m.group(1))
    # Fallback: count MISMATCH lines
    return sum(1 for line in text.splitlines() if re.search(r"\bmismatch\b", line, re.IGNORECASE))


def _check_passed(stdout: str, stderr: str, returncode: int) -> bool:
    combined = stdout + stderr
    # VerilogEval: "Mismatches: 0 in N samples"
    m = re.search(r"Mismatches:\s*(\d+)", combined)
    if m:
        return int(m.group(1)) == 0
    # Explicit PASS keyword
    if re.search(r"\bPASS\b", stdout, re.IGNORECASE):
        if not re.search(r"\b(FAIL|MISMATCH|ERROR)\b", stdout, re.IGNORECASE):
            return True
    # Explicit FAIL keyword
    if re.search(r"\b(FAIL|MISMATCH)\b", stdout, re.IGNORECASE):
        return False
    return returncode == 0
