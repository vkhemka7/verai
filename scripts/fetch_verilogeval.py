#!/usr/bin/env python3
"""
Download VerilogEval v2 spec-to-RTL dataset from NVlabs/verilog-eval.

The repo stores per-problem files in dataset_spec-to-rtl/:
  ProbNNN_<name>_prompt.txt   — natural-language spec
  ProbNNN_<name>_ref.sv       — reference (canonical) solution
  ProbNNN_<name>_test.sv      — testbench

Saves each problem as:
  data/verilogeval/<problem_id>/spec.txt
  data/verilogeval/<problem_id>/reference.v
  data/verilogeval/<problem_id>/testbench.v

Drops any problem whose reference solution fails its own testbench.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from verai.sim import simulate_verilogeval, make_top_module, DEFAULT_TIMEOUT

GITHUB_API = "https://api.github.com/repos/NVlabs/verilog-eval"
RAW_BASE = "https://raw.githubusercontent.com/NVlabs/verilog-eval/main"
DATASET_DIR = "dataset_spec-to-rtl"


def list_dataset_files() -> list[str]:
    """Return all file paths inside dataset_spec-to-rtl/ via GitHub API."""
    url = f"{GITHUB_API}/git/trees/HEAD?recursive=1"
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    tree = r.json().get("tree", [])
    return [
        x["path"]
        for x in tree
        if x["path"].startswith(DATASET_DIR + "/") and x["type"] == "blob"
    ]


def group_problems(file_paths: list[str]) -> dict[str, dict[str, str]]:
    """
    Group file paths by problem id.

    Returns {problem_id: {"prompt": path, "ref": path, "test": path}}
    """
    problems: dict[str, dict[str, str]] = defaultdict(dict)
    for path in file_paths:
        fname = Path(path).name
        # ProbNNN_<name>_prompt.txt  or  _ref.sv  or  _test.sv
        m = re.match(r"(Prob\d+_\w+?)_(prompt|ref|test)\.(txt|sv)$", fname)
        if m:
            prob_id = m.group(1)
            kind = m.group(2)
            problems[prob_id][kind] = path
    return dict(problems)


def fetch_text(path: str) -> str:
    url = f"{RAW_BASE}/{path}"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return r.text


def fetch_all(
    out_dir: Path,
    timeout: float = DEFAULT_TIMEOUT,
    dry_run: bool = False,
    limit: int | None = None,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Listing dataset files from GitHub...")
    file_paths = list_dataset_files()
    problems = group_problems(file_paths)
    print(f"Found {len(problems)} problems in {DATASET_DIR}/")

    prob_ids = sorted(problems.keys())
    if limit:
        prob_ids = prob_ids[:limit]
        print(f"Limiting to {limit} problems")

    kept = 0
    dropped_missing = 0
    dropped_sim = 0

    for prob_id in tqdm(prob_ids, desc="Fetching & validating"):
        p = problems[prob_id]
        if not all(k in p for k in ("prompt", "ref", "test")):
            tqdm.write(f"  SKIP {prob_id}: missing files {set(p.keys())}")
            dropped_missing += 1
            continue

        try:
            spec = fetch_text(p["prompt"])
            reference = fetch_text(p["ref"])
            testbench = fetch_text(p["test"])
        except Exception as e:
            tqdm.write(f"  SKIP {prob_id}: fetch error: {e}")
            dropped_missing += 1
            continue

        if not dry_run:
            # Testbench expects TopModule (DUT) + RefModule (reference).
            # Validate by renaming the reference as TopModule.
            top_src = make_top_module(reference)
            result = simulate_verilogeval(
                top_module_src=top_src,
                testbench_src=testbench,
                reference_src=reference,
                timeout=timeout,
            )
            if not result.passed:
                dropped_sim += 1
                tqdm.write(
                    f"  DROP {prob_id}: reference fails testbench "
                    f"({result.error_summary})"
                )
                continue

        prob_dir = out_dir / prob_id
        prob_dir.mkdir(parents=True, exist_ok=True)
        (prob_dir / "spec.txt").write_text(spec)
        (prob_dir / "reference.v").write_text(reference)
        (prob_dir / "testbench.v").write_text(testbench)
        kept += 1

    print(
        f"\nResults: {kept} kept, {dropped_missing} dropped (missing/fetch error), "
        f"{dropped_sim} dropped (reference fails sim)"
    )
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/verilogeval")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Skip simulation validation (for testing fetch logic)"
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Fetch only the first N problems"
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    n = fetch_all(out_dir, timeout=args.timeout, dry_run=args.dry_run, limit=args.limit)
    print(f"Total problems saved: {n}")


if __name__ == "__main__":
    main()
