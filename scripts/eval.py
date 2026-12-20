#!/usr/bin/env python3
"""
Evaluate any model over the testset, with optional feedback-driven retry.

Usage:
    uv run scripts/eval.py --model claude-opus-4-8 --testset data/testset.jsonl
    uv run scripts/eval.py --model mlx://mlx-community/Qwen2.5-Coder-7B-Instruct-4bit

Each run is logged to data/runs/<run_id>.jsonl with model, template version,
seed, date, and per-example results.

--limit N takes a seeded stratified sample (balanced across operators), not
the first N rows — so small-N runs are representative.

--mode controls what the model receives:
  fix        (default) spec + buggy code -> corrected module
  spec_only  spec only -> write module from scratch (memorization check)
  code_only  buggy code only, no spec -> corrected module (spec ablation)

--feedback controls retry behaviour when an attempt fails:
  none            no retry; max 1 attempt regardless of --max-attempts
  errors          retry with a message describing the failure category
  errors+mismatch like errors, but sim_fail also includes the mismatch count

--load-attempt1 PATH
  Load an existing run JSONL as attempt-1 results (useful when greedy
  decoding is deterministic and you want to skip re-running attempt 1).
  Only examples whose fingerprint appears in the file are skipped;
  unmatched examples still run attempt 1 normally.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from verai.model import Model, ModelResult, PROMPT_VERSION, build_prompt, extract_verilog
from verai.sim import simulate_verilogeval, make_top_module, DEFAULT_TIMEOUT

# Failure categories (mutually exclusive, in priority order)
FAIL_CATEGORIES = ("no_code", "compile_fail", "identical", "sim_fail", "pass")


def run_id(model_name: str, seed: int, mode: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    h = hashlib.md5(f"{model_name}{seed}{ts}{mode}".encode()).hexdigest()[:6]
    safe = model_name.replace("/", "_").replace(":", "_")
    return f"{ts}_{safe}_{mode}_{h}"


def stratified_sample(examples: list[dict], n: int, seed: int) -> list[dict]:
    """Return n examples sampled with equal representation per operator."""
    rng = random.Random(seed)
    by_op: dict[str, list[dict]] = defaultdict(list)
    for ex in examples:
        by_op[ex["operator"]].append(ex)
    for op in by_op:
        rng.shuffle(by_op[op])

    result: list[dict] = []
    ops = sorted(by_op.keys())
    while len(result) < n:
        progress = False
        for op in ops:
            if by_op[op] and len(result) < n:
                result.append(by_op[op].pop(0))
                progress = True
        if not progress:
            break
    return result


def classify(
    result_extracted_code: str | None,
    buggy_code: str,
    sim: dict | None,
    mode: str = "fix",
) -> str:
    if result_extracted_code is None:
        return "no_code"
    if sim is None:
        return "no_code"
    if not sim["compiled"]:
        return "compile_fail"
    if mode != "spec_only":
        extracted_norm = " ".join(make_top_module(result_extracted_code).split())
        buggy_norm = " ".join(make_top_module(buggy_code).split())
        if extracted_norm == buggy_norm:
            return "identical"
    if sim["passed"]:
        return "pass"
    return "sim_fail"


def run_sim(
    code: str | None,
    testbench: str,
    reference_src: str,
    timeout: float,
) -> dict | None:
    """Run simulation for a given code string; return sim dict or None."""
    if not code or not testbench:
        return None
    top_src = make_top_module(code)
    sr = simulate_verilogeval(
        top_module_src=top_src,
        testbench_src=testbench,
        reference_src=reference_src,
        timeout=timeout,
    )
    return {
        "compiled": sr.compiled,
        "passed": sr.passed,
        "mismatch_count": sr.mismatch_count,
        "timed_out": sr.timed_out,
    }


def build_feedback_msg(category: str, sim_result: dict | None, feedback_mode: str) -> str:
    """Build a feedback message to give the model on retry."""
    if category == "no_code":
        return (
            "Your response did not contain a Verilog code block. "
            "Output only the corrected module inside a ```verilog code block."
        )
    if category == "compile_fail":
        return (
            "The Verilog module you provided fails to compile. "
            "Fix the syntax error and output only the corrected module."
        )
    if category == "identical":
        return (
            "The module you returned is identical to the buggy input — no changes were made. "
            "Identify the specific bug and fix it."
        )
    if category == "sim_fail":
        if feedback_mode == "errors+mismatch" and sim_result:
            mc = sim_result.get("mismatch_count", 0)
            return (
                f"The module compiled but failed simulation ({mc} mismatched output vectors). "
                "Re-examine the logic and fix the bug."
            )
        return (
            "The module compiled but failed simulation — it produces wrong outputs. "
            "Re-examine the logic and fix the bug."
        )
    return ""


def _synthetic_response(extracted_code: str | None) -> str:
    """Build a synthetic assistant turn from extracted_code (for loaded attempt-1 results)."""
    if extracted_code is None:
        return ""
    return f"```verilog\n{extracted_code}\n```"


def load_attempt1(path: Path) -> dict[str, dict]:
    """Load an existing run JSONL; return dict keyed by fingerprint."""
    results: dict[str, dict] = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "_meta" in row:
                continue
            fp = row.get("fingerprint", "")
            if fp:
                results[fp] = row
    return results


def evaluate(
    model_name: str,
    testset_path: Path,
    out_dir: Path,
    max_new_tokens: int,
    timeout: float,
    seed: int,
    limit: int | None,
    mode: str = "fix",
    adapter_path: str | None = None,
    max_attempts: int = 1,
    feedback: str = "none",
    load_attempt1_path: Path | None = None,
) -> None:
    model = Model.from_name(model_name, adapter_path=adapter_path)

    with testset_path.open() as f:
        examples = [json.loads(line) for line in f if line.strip()]

    if limit:
        examples = stratified_sample(examples, limit, seed)

    # Load pre-computed attempt-1 results if provided
    attempt1_cache: dict[str, dict] = {}
    if load_attempt1_path:
        attempt1_cache = load_attempt1(load_attempt1_path)
        print(f"Loaded {len(attempt1_cache)} attempt-1 results from {load_attempt1_path}")

    # feedback=none → only 1 attempt regardless of --max-attempts
    effective_max_attempts = 1 if feedback == "none" else max_attempts

    rid = run_id(model_name, seed, mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{rid}.jsonl"

    run_meta = {
        "run_id": rid,
        "model": model.name,
        "mode": mode,
        "prompt_version": PROMPT_VERSION,
        "seed": seed,
        "date": datetime.now(timezone.utc).isoformat(),
        "testset": str(testset_path),
        "n_examples": len(examples),
        "stratified_limit": limit,
        "adapter_path": adapter_path,
        "max_attempts": effective_max_attempts,
        "feedback": feedback,
        "load_attempt1": str(load_attempt1_path) if load_attempt1_path else None,
    }

    per_op_pass: dict[str, list[bool]] = defaultdict(list)       # attempt-1 pass (for pass@1)
    per_op_best: dict[str, list[bool]] = defaultdict(list)       # best across all attempts
    per_category: dict[str, int] = defaultdict(int)              # attempt-1 categories
    per_op_category: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    with out_file.open("w") as fout:
        fout.write(json.dumps({"_meta": run_meta}) + "\n")

        for ex in tqdm(examples, desc=f"Eval {model_name} [{mode}]"):
            spec = ex["spec"]
            buggy = ex["buggy_code"]
            operator = ex.get("operator", "unknown")
            fingerprint = ex.get("fingerprint", "")
            problem_id = ex.get("problem_id", "")

            # Load testbench and reference
            testbench = ex.get("testbench", "")
            if not testbench:
                tb_path = Path("data/verilogeval") / problem_id / "testbench.v"
                if tb_path.exists():
                    testbench = tb_path.read_text()

            reference_src = ex.get("reference_code", "")
            if not reference_src:
                ref_path = Path("data/verilogeval") / problem_id / "reference.v"
                if ref_path.exists():
                    reference_src = ref_path.read_text()

            attempts: list[dict] = []

            # -------------------------------------------------------------------
            # Attempt 1
            # -------------------------------------------------------------------
            if fingerprint in attempt1_cache:
                # Reuse cached attempt-1 result (e.g., from an existing greedy run)
                a1 = attempt1_cache[fingerprint]
                a1_code = a1.get("extracted_code")
                a1_sim = a1.get("sim")
                a1_category = a1.get("category", classify(a1_code, buggy, a1_sim, mode))
                a1_passed = a1_category == "pass"
                a1_latency = a1.get("latency_s", 0.0)
                a1_truncated = a1.get("truncated", False)
                a1_error = a1.get("error")

                # Reconstruct conversation for potential retry
                system_prompt, user_msg = build_prompt(spec, buggy, mode)
                conversation = [
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": _synthetic_response(a1_code)},
                ]
                live_result: ModelResult | None = None
            else:
                # Run attempt 1
                live_result = model.fix(
                    spec=spec, buggy_code=buggy, max_new_tokens=max_new_tokens, mode=mode
                )
                a1_code = live_result.extracted_code
                a1_sim = run_sim(a1_code, testbench, reference_src, timeout)
                a1_category = classify(a1_code, buggy, a1_sim, mode)
                a1_passed = a1_category == "pass"
                a1_latency = live_result.latency_s
                a1_truncated = live_result.truncated
                a1_error = live_result.error
                conversation = live_result.conversation
                system_prompt = live_result.system_prompt

            attempts.append({
                "attempt": 1,
                "category": a1_category,
                "passed": a1_passed,
                "latency_s": round(a1_latency, 3),
                "truncated": a1_truncated,
                "error": a1_error,
                "sim": a1_sim,
                "extracted_code": a1_code,
            })

            # -------------------------------------------------------------------
            # Retry attempts 2..N
            # -------------------------------------------------------------------
            best_category = a1_category
            best_passed = a1_passed
            best_sim = a1_sim
            best_code = a1_code
            prev_conversation = conversation
            prev_system = system_prompt or build_prompt(spec, buggy, mode)[0]

            if feedback != "none" and not a1_passed and effective_max_attempts > 1:
                for attempt_num in range(2, effective_max_attempts + 1):
                    feedback_msg = build_feedback_msg(best_category, best_sim, feedback)
                    if not feedback_msg:
                        break

                    # Build a synthetic ModelResult to pass to continue_conversation
                    # when attempt 1 came from the cache (no live ModelResult)
                    if prev_conversation is None:
                        sys_p, usr_p = build_prompt(spec, buggy, mode)
                        prev_conversation = [
                            {"role": "user", "content": usr_p},
                            {"role": "assistant", "content": _synthetic_response(best_code)},
                        ]
                        prev_system = sys_p

                    stub = ModelResult(
                        model_name=model.name,
                        prompt_version=PROMPT_VERSION,
                        raw_response="",
                        extracted_code=best_code,
                        truncated=False,
                        latency_s=0.0,
                        conversation=prev_conversation,
                        system_prompt=prev_system,
                    )

                    result = model.continue_conversation(
                        stub, feedback_msg, max_new_tokens=max_new_tokens
                    )

                    code = result.extracted_code
                    sim = run_sim(code, testbench, reference_src, timeout)
                    category = classify(code, buggy, sim, mode)
                    passed = category == "pass"

                    attempts.append({
                        "attempt": attempt_num,
                        "category": category,
                        "passed": passed,
                        "latency_s": round(result.latency_s, 3),
                        "truncated": result.truncated,
                        "error": result.error,
                        "sim": sim,
                        "extracted_code": code,
                    })

                    # Always update state for next retry, even if still failing
                    best_category = category
                    best_sim = sim
                    best_code = code
                    prev_conversation = result.conversation
                    prev_system = result.system_prompt or prev_system

                    if passed:
                        best_passed = True
                        break

            # Track stats (pass@1 and best)
            per_op_pass[operator].append(a1_passed)
            per_op_best[operator].append(best_passed)
            per_category[a1_category] += 1
            per_op_category[operator][a1_category] += 1

            record = {
                "problem_id": problem_id,
                "fingerprint": fingerprint,
                "operator": operator,
                "category": best_category,
                "passed": best_passed,
                "attempt_1_category": a1_category,
                "attempt_1_passed": a1_passed,
                "attempts_used": len(attempts),
                "attempts": attempts,
                "truncated": any(a.get("truncated") for a in attempts),
                "error": next((a.get("error") for a in attempts if a.get("error")), None),
                "sim": best_sim,
                "extracted_code": best_code,
            }
            fout.write(json.dumps(record) + "\n")

    _print_summary(
        model_name, mode, feedback, effective_max_attempts,
        per_op_pass, per_op_best, per_category, per_op_category, out_file,
    )


def _print_summary(
    model_name: str,
    mode: str,
    feedback: str,
    max_attempts: int,
    per_op_pass: dict,
    per_op_best: dict,
    per_category: dict,
    per_op_category: dict,
    out_file: Path,
) -> None:
    all_pass1 = [v for vals in per_op_pass.values() for v in vals]
    all_best = [v for vals in per_op_best.values() for v in vals]
    n = len(all_pass1)

    per_op_rate1 = {op: sum(v) / len(v) for op, v in per_op_pass.items() if v}
    per_op_rate_best = {op: sum(v) / len(v) for op, v in per_op_best.items() if v}
    macro_1 = sum(per_op_rate1.values()) / len(per_op_rate1) if per_op_rate1 else 0.0
    macro_best = sum(per_op_rate_best.values()) / len(per_op_rate_best) if per_op_rate_best else 0.0

    print(f"\n{'='*62}")
    print(f"Model:              {model_name}")
    print(f"Mode:               {mode}")
    print(f"Feedback:           {feedback}  (max {max_attempts} attempts)")
    print(f"Prompt version:     {PROMPT_VERSION}")
    print(f"Examples:           {n}")
    print(f"pass@1 (micro):     {sum(all_pass1)/n:.3f} ({sum(all_pass1)}/{n})")
    if max_attempts > 1:
        print(f"pass@{max_attempts} (micro):     {sum(all_best)/n:.3f} ({sum(all_best)}/{n})")
    print(f"pass@1 (macro-avg): {macro_1:.3f}")
    if max_attempts > 1:
        print(f"pass@{max_attempts} (macro-avg): {macro_best:.3f}")

    print(f"\nAttempt-1 failure breakdown:")
    for cat in FAIL_CATEGORIES:
        cnt = per_category.get(cat, 0)
        pct = 100 * cnt / n if n else 0
        print(f"  {cat:20s}  {cnt:4d}  ({pct:.1f}%)")

    print(f"\nPer operator (pass@1 / pass@{max_attempts}):")
    for op in sorted(per_op_pass):
        v1 = per_op_pass[op]
        vb = per_op_best.get(op, v1)
        p1 = sum(v1) / len(v1) if v1 else 0.0
        pb = sum(vb) / len(vb) if vb else 0.0
        cats = per_op_category.get(op, {})
        cat_str = "  ".join(f"{c[:2]}={cats.get(c,0)}" for c in FAIL_CATEGORIES)
        if max_attempts > 1:
            print(f"  {op:40s}  {p1:.3f}/{pb:.3f} ({sum(v1)}/{len(v1)})  [{cat_str}]")
        else:
            print(f"  {op:40s}  {p1:.3f} ({sum(v1):3d}/{len(v1):3d})  [{cat_str}]")

    print(f"\nResults: {out_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--testset", default="data/testset.jsonl")
    parser.add_argument("--out-dir", default="data/runs")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Stratified random sample of N examples (balanced by operator)",
    )
    parser.add_argument(
        "--mode", choices=["fix", "spec_only", "code_only"], default="fix",
    )
    parser.add_argument(
        "--adapter-path", default=None,
        help="Path to LoRA adapter directory (mlx models only)",
    )
    parser.add_argument(
        "--max-attempts", type=int, default=1,
        help="Maximum number of attempts per example (default 1)",
    )
    parser.add_argument(
        "--feedback", choices=["none", "errors", "errors+mismatch"], default="none",
        help="Feedback mode: none=no retry, errors=describe failure, errors+mismatch=include mismatch count",
    )
    parser.add_argument(
        "--load-attempt1", default=None, type=Path,
        help="Load an existing run JSONL as attempt-1 (skip re-running matched fingerprints)",
    )
    args = parser.parse_args()

    evaluate(
        model_name=args.model,
        testset_path=Path(args.testset),
        out_dir=Path(args.out_dir),
        max_new_tokens=args.max_new_tokens,
        timeout=args.timeout,
        seed=args.seed,
        limit=args.limit,
        mode=args.mode,
        adapter_path=args.adapter_path,
        max_attempts=args.max_attempts,
        feedback=args.feedback,
        load_attempt1_path=args.load_attempt1,
    )


if __name__ == "__main__":
    main()
