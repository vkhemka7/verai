"""Tests for verai/sim.py."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from verai.sim import simulate, simulate_verilogeval, make_top_module, SimResult

# ---------------------------------------------------------------------------
# Minimal Verilog fixtures
# ---------------------------------------------------------------------------

SIMPLE_AND_MODULE = """\
module and_gate(input a, input b, output y);
  assign y = a & b;
endmodule
"""

PASSING_TB = """\
`timescale 1ns/1ps
module tb;
  reg a, b;
  wire y;
  and_gate dut(.a(a), .b(b), .y(y));

  initial begin
    a=0; b=0; #10;
    a=1; b=0; #10;
    a=1; b=1; #10;
    if (y !== 1'b1) begin
      $display("FAIL: expected y=1 when a=1 b=1, got %b", y);
      $finish;
    end
    $display("PASS");
    $finish;
  end
endmodule
"""

FAILING_TB = """\
`timescale 1ns/1ps
module tb;
  reg a, b;
  wire y;
  and_gate dut(.a(a), .b(b), .y(y));

  initial begin
    a=0; b=0; #10;
    // Expect y=1 when inputs are 0 — this should FAIL for AND gate
    if (y !== 1'b1) begin
      $display("FAIL: mismatch");
      $finish;
    end
    $display("PASS");
    $finish;
  end
endmodule
"""

SYNTAX_ERROR_MODULE = """\
module broken(
  input a
  output y  // missing comma
  assign y = a;
endmodule
"""

INFINITE_LOOP_MODULE = """\
module looper(input clk, output reg q);
  always @(posedge clk) q <= ~q;
endmodule
"""

INFINITE_LOOP_TB = """\
`timescale 1ns/1ps
module tb;
  reg clk;
  wire q;
  looper dut(.clk(clk), .q(q));
  initial clk = 0;
  always #5 clk = ~clk;  // runs forever
  // No $finish — this will loop
endmodule
"""


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_passing_simulation():
    result = simulate(SIMPLE_AND_MODULE, PASSING_TB)
    assert result.compiled, f"Should compile; stderr: {result.compile_stderr}"
    assert result.passed, f"Should pass; stdout: {result.stdout}"
    assert not result.timed_out


def test_failing_simulation():
    result = simulate(SIMPLE_AND_MODULE, FAILING_TB)
    assert result.compiled, f"Should compile; stderr: {result.compile_stderr}"
    assert not result.passed, "Should fail (testbench expects wrong output)"
    assert not result.timed_out


def test_compile_error():
    result = simulate(SYNTAX_ERROR_MODULE, PASSING_TB)
    assert not result.compiled
    assert not result.passed
    assert len(result.compile_stderr) > 0


def test_timeout():
    result = simulate(INFINITE_LOOP_MODULE, INFINITE_LOOP_TB, timeout=3.0)
    # Should either timeout or fail (some iverilog versions detect infinite loops)
    assert result.timed_out or not result.passed


def test_sim_result_error_summary_pass():
    r = SimResult(compiled=True, passed=True, mismatch_count=0,
                  timed_out=False, stderr="", stdout="PASS")
    assert r.error_summary == "pass"


def test_sim_result_error_summary_timeout():
    r = SimResult(compiled=True, passed=False, mismatch_count=0,
                  timed_out=True, stderr="")
    assert r.error_summary == "timed_out"


def test_sim_result_error_summary_compile():
    r = SimResult(compiled=False, passed=False, mismatch_count=0,
                  timed_out=False, stderr="syntax error",
                  compile_stderr="syntax error")
    assert "compile_error" in r.error_summary


# VerilogEval-style (TopModule + RefModule) tests
REF_AND = """\
module RefModule(input a, input b, output y);
  assign y = a & b;
endmodule
"""

TOP_AND = """\
module TopModule(input a, input b, output y);
  assign y = a & b;
endmodule
"""

TOP_AND_BUGGY = """\
module TopModule(input a, input b, output y);
  assign y = a | b;  // wrong: OR instead of AND
endmodule
"""

VERILOGEVAL_TB = """\
`timescale 1ns/1ps
module tb;
  reg a, b;
  wire y_ref, y_dut;
  RefModule ref1(.a(a), .b(b), .y(y_ref));
  TopModule dut1(.a(a), .b(b), .y(y_dut));

  integer mismatches;
  integer i;
  initial begin
    mismatches = 0;
    for (i = 0; i < 4; i = i + 1) begin
      {a, b} = i[1:0]; #5;
      if (y_ref !== y_dut) mismatches = mismatches + 1;
    end
    $display("Mismatches: %0d in 4 samples", mismatches);
    $finish;
  end
endmodule
"""


def test_verilogeval_pass():
    result = simulate_verilogeval(TOP_AND, VERILOGEVAL_TB, REF_AND)
    assert result.compiled
    assert result.passed
    assert result.mismatch_count == 0


def test_verilogeval_fail():
    result = simulate_verilogeval(TOP_AND_BUGGY, VERILOGEVAL_TB, REF_AND)
    assert result.compiled
    assert not result.passed
    assert result.mismatch_count > 0


def test_make_top_module():
    src = "module my_adder(input a, output b); assign b = a; endmodule"
    renamed = make_top_module(src)
    assert "module TopModule" in renamed
    assert "module my_adder" not in renamed
