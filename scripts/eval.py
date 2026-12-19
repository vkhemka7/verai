#!/usr/bin/env python3
"""
Evaluate any model over the testset.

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
from verai.model import Model, PROMPT_VERSION
from verai.sim import simulate_verilogeval, make_top_module, DEFAULT_TIMEOUT

# Failure categories (mutually exclusive, in priority order)
#   no_code          – model produced no extractable code block
#   compile_fail     – code extracted but iverilog rejected it
#   identical        – compiled, but output is character-for-character the buggy input
#   sim_fail         – compiled, different from input, but still wrong
#   pass             – simulation passes
FAIL_CATEGORIES = ("no_code", "compile_fail", "identical", "sim_fail", "pass")


def run_id(model_name: str, seed: int, mode: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    h = hashlib.md5(f"{model_name}{seed}{ts}{mode}".encode()).hexdigest()[:6]
    safe = model_name.replace("/", "_").replace(":", "_")
    return f"{ts}_{safe}_{mode}_{h}"


def stratified_sample(examples: list[dict], n: int, seed: int) -> list[dict]:
    """
    Return n examples sampled with equal representation per operator.

    Groups by operator, shuffles each group with the given seed, then
    round-robins across operators so every operator contributes roughly
    equally regardless of its proportion in the full set.
    """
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
    # Identical check only applies when the model received the buggy code as input.
    # In spec_only mode no buggy code is shown, so copy-paste is impossible.
    if mode != "spec_only":
        # Normalize both sides: apply make_top_module so "RefModule" vs "TopModule"
        # naming differences don't prevent detection of copy-paste failures.
        extracted_norm = " ".join(make_top_module(result_extracted_code).split())
        buggy_norm = " ".join(make_top_module(buggy_code).split())
        if extracted_norm == buggy_norm:
            return "identical"
    if sim["passed"]:
        return "pass"
    return "sim_fail"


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
) -> None:
    model = Model.from_name(model_name, adapter_path=adapter_path)

    with testset_path.open() as f:
        examples = [json.loads(line) for line in f if line.strip()]

    if limit:
        examples = stratified_sample(examples, limit, seed)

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
    }

    per_op_pass: dict[str, list[bool]] = defaultdict(list)
    per_category: dict[str, int] = defaultdict(int)
    per_op_category: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    with out_file.open("w") as fout:
        fout.write(json.dumps({"_meta": run_meta}) + "\n")

        for ex in tqdm(examples, desc=f"Eval {model_name} [{mode}]"):
            spec = ex["spec"]
            buggy = ex["buggy_code"]
            operator = ex.get("operator", "unknown")
            fingerprint = ex.get("fingerprint", "")

            testbench = ex.get("testbench", "")
            if not testbench:
                prob_id = ex.get("problem_id", "")
                tb_path = Path("data/verilogeval") / prob_id / "testbench.v"
                if tb_path.exists():
                    testbench = tb_path.read_text()

            result = model.fix(
                spec=spec, buggy_code=buggy, max_new_tokens=max_new_tokens, mode=mode
            )

            sim_result: dict | None = None

            if result.extracted_code and testbench:
                reference_src = ex.get("reference_code", "")
                if not reference_src:
                    ref_path = Path("data/verilogeval") / ex.get("problem_id", "") / "reference.v"
                    if ref_path.exists():
                        reference_src = ref_path.read_text()

                top_src = make_top_module(result.extracted_code)
                sr = simulate_verilogeval(
                    top_module_src=top_src,
                    testbench_src=testbench,
                    reference_src=reference_src,
                    timeout=timeout,
                )
                sim_result = {
                    "compiled": sr.compiled,
                    "passed": sr.passed,
                    "mismatch_count": sr.mismatch_count,
                    "timed_out": sr.timed_out,
                }

            category = classify(result.extracted_code, buggy, sim_result, mode)
            passed = category == "pass"
            per_op_pass[operator].append(passed)
            per_category[category] += 1
            per_op_category[operator][category] += 1

            record = {
                "problem_id": ex.get("problem_id"),
                "fingerprint": fingerprint,
                "operator": operator,
                "category": category,
                "passed": passed,
                "truncated": result.truncated,
                "latency_s": round(result.latency_s, 3),
                "error": result.error,
                "sim": sim_result,
                "extracted_code": result.extracted_code,
            }
            fout.write(json.dumps(record) + "\n")

    _print_summary(model_name, mode, per_op_pass, per_category, per_op_category, out_file)


def _print_summary(
    model_name: str,
    mode: str,
    per_op_pass: dict,
    per_category: dict,
    per_op_category: dict,
    out_file: Path,
) -> None:
    all_passed = [v for vals in per_op_pass.values() for v in vals]
    n = len(all_passed)
    overall = sum(all_passed) / n if n else 0.0

    per_op_rates = {
        op: sum(vals) / len(vals)
        for op, vals in per_op_pass.items() if vals
    }
    macro_avg = sum(per_op_rates.values()) / len(per_op_rates) if per_op_rates else 0.0

    print(f"\n{'='*62}")
    print(f"Model:              {model_name}")
    print(f"Mode:               {mode}")
    print(f"Prompt version:     {PROMPT_VERSION}")
    print(f"Examples:           {n}")
    print(f"pass@1 (micro):     {overall:.3f} ({sum(all_passed)}/{n})")
    print(f"pass@1 (macro-avg): {macro_avg:.3f}  [mean of per-operator rates]")

    print(f"\nFailure breakdown:")
    for cat in FAIL_CATEGORIES:
        cnt = per_category.get(cat, 0)
        pct = 100 * cnt / n if n else 0
        print(f"  {cat:20s}  {cnt:4d}  ({pct:.1f}%)")

    print(f"\nPer operator:")
    for op in sorted(per_op_pass):
        vals = per_op_pass[op]
        p = sum(vals) / len(vals) if vals else 0.0
        cats = per_op_category.get(op, {})
        cat_str = "  ".join(
            f"{c[:2]}={cats.get(c,0)}" for c in FAIL_CATEGORIES
        )
        print(f"  {op:40s}  {p:.3f} ({sum(vals):3d}/{len(vals):3d})  [{cat_str}]")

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
        help=(
            "fix (default): spec+buggy->corrected; "
            "spec_only: spec only->write from scratch; "
            "code_only: buggy code only->corrected"
        ),
    )
    parser.add_argument(
        "--adapter-path", default=None,
        help="Path to LoRA adapter directory (mlx models only)",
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
    )


if __name__ == "__main__":
    main()
