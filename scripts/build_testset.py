#!/usr/bin/env python3
"""
Apply mutators to every reference solution in data/verilogeval/ and keep
only mutants that compile but FAIL the testbench. Write data/testset.jsonl.

Usage:
    uv run scripts/build_testset.py [--operators flip_comparison,off_by_one_constant]
    uv run scripts/build_testset.py --max-global-per-operator 100
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from verai.mutate import generate_mutants, all_operator_names, DEFAULT_OPERATORS
from verai.sim import simulate_verilogeval, make_top_module, DEFAULT_TIMEOUT

DEFAULT_MAX_PER_PROBLEM = 10
DEFAULT_MAX_PER_OPERATOR = 5


def build_testset(
    data_dir: Path,
    out_path: Path,
    operators: list[str],
    max_per_problem: int,
    max_per_operator: int,
    max_global_per_operator: int | None,
    timeout: float,
    seed: int,
) -> dict[str, int]:
    problems = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if not problems:
        print(f"No problem directories found in {data_dir}")
        return {}

    counts: dict[str, int] = defaultdict(int)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Global dedup: two different problems can produce the same mutant source
    # (e.g. remove_reset on two structurally identical designs). Track across
    # all problems so duplicates never enter the testset.
    global_seen_fps: set[str] = set()

    with out_path.open("w") as fout:
        for prob_dir in tqdm(problems, desc="Problems"):
            ref_file = prob_dir / "reference.v"
            tb_file = prob_dir / "testbench.v"
            spec_file = prob_dir / "spec.txt"

            if not (ref_file.exists() and tb_file.exists() and spec_file.exists()):
                continue

            source = ref_file.read_text()
            testbench = tb_file.read_text()
            spec = spec_file.read_text()
            problem_id = prob_dir.name

            mutants = generate_mutants(
                source,
                operators=operators,
                seed=seed,
                max_per_operator=max_per_operator,
            )

            kept_this_problem = 0

            for mutant in mutants:
                if kept_this_problem >= max_per_problem:
                    break

                fp = mutant.fingerprint
                if fp in global_seen_fps:
                    continue

                if (
                    max_global_per_operator is not None
                    and counts[mutant.spec.operator] >= max_global_per_operator
                ):
                    continue

                global_seen_fps.add(fp)

                top_src = make_top_module(mutant.source)
                result = simulate_verilogeval(
                    top_module_src=top_src,
                    testbench_src=testbench,
                    reference_src=source,
                    timeout=timeout,
                )

                if not result.compiled or result.passed:
                    continue

                record = {
                    "problem_id": problem_id,
                    "spec": spec,
                    "buggy_code": mutant.source,
                    "reference_code": source,
                    "operator": mutant.spec.operator,
                    "mutation_location": mutant.spec.location,
                    "original_text": mutant.spec.original_text,
                    "mutated_text": mutant.spec.mutated_text,
                    "fingerprint": fp,
                }
                fout.write(json.dumps(record) + "\n")
                counts[mutant.spec.operator] += 1
                kept_this_problem += 1

    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/verilogeval")
    parser.add_argument("--out", default="data/testset.jsonl")
    parser.add_argument(
        "--operators",
        default=",".join(DEFAULT_OPERATORS),
        help="Comma-separated list of mutation operators to apply",
    )
    parser.add_argument("--max-per-problem", type=int, default=DEFAULT_MAX_PER_PROBLEM)
    parser.add_argument("--max-per-operator", type=int, default=DEFAULT_MAX_PER_OPERATOR,
                        help="Per-operator cap per problem call")
    parser.add_argument(
        "--max-global-per-operator", type=int, default=None,
        help="Global cap per operator across all problems. Set to ~30%% of "
             "expected total to balance the distribution."
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    operators = [op.strip() for op in args.operators.split(",")]
    print(f"Operators: {operators}")
    if args.max_global_per_operator:
        print(f"Global cap per operator: {args.max_global_per_operator}")

    data_dir = Path(args.data_dir)
    out_path = Path(args.out)

    counts = build_testset(
        data_dir=data_dir,
        out_path=out_path,
        operators=operators,
        max_per_problem=args.max_per_problem,
        max_per_operator=args.max_per_operator,
        max_global_per_operator=args.max_global_per_operator,
        timeout=args.timeout,
        seed=args.seed,
    )

    total = sum(counts.values())
    print(f"\nTestset written to {out_path}: {total} examples")
    print("\nCounts per operator:")
    for op, count in sorted(counts.items()):
        pct = 100 * count / total if total else 0
        print(f"  {op:40s} {count:4d}  ({pct:.1f}%)")


if __name__ == "__main__":
    main()
