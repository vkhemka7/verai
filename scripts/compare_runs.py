#!/usr/bin/env python3
"""
Print a side-by-side pass-rate comparison across multiple eval run files.

Usage:
    uv run scripts/compare_runs.py data/runs/run_A.jsonl data/runs/run_B.jsonl ...

Each run file must have been produced by eval.py.  The script reads the _meta
header for model/mode labels and computes per-operator pass rates from the
remaining rows, then prints an aligned table with one column per run.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def load_run(path: Path) -> tuple[dict, dict[str, list[bool]]]:
    """Return (meta, {operator: [passed, ...]})."""
    meta: dict = {}
    per_op: dict[str, list[bool]] = defaultdict(list)
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "_meta" in row:
                meta = row["_meta"]
            else:
                op = row.get("operator", "unknown")
                per_op[op].append(row.get("passed", False))
    return meta, per_op


def pass_rate(vals: list[bool]) -> float:
    return sum(vals) / len(vals) if vals else float("nan")


def label(meta: dict) -> str:
    model = meta.get("model", "?")
    # Shorten mlx:// prefix
    model = model.replace("mlx://mlx-community/", "")
    mode = meta.get("mode", "fix")
    return f"{model}\n[{mode}]"


def main():
    if len(sys.argv) < 2:
        print("Usage: compare_runs.py <run1.jsonl> [run2.jsonl ...]")
        sys.exit(1)

    paths = [Path(p) for p in sys.argv[1:]]
    runs: list[tuple[dict, dict[str, list[bool]]]] = [load_run(p) for p in paths]

    # Union of all operators, sorted
    all_ops: set[str] = set()
    for _, per_op in runs:
        all_ops.update(per_op.keys())
    ops = sorted(all_ops)

    # Build column labels (possibly multi-line; use first line for width)
    col_labels = [label(meta) for meta, _ in runs]
    col_first_lines = [lbl.split("\n")[0] for lbl in col_labels]
    col_width = max(10, max(len(l) for l in col_first_lines))
    op_width = max(len(op) for op in ops) if ops else 20
    op_width = max(op_width, len("operator"))

    # Header
    header_rows = max(len(lbl.split("\n")) for lbl in col_labels)
    label_lines = [lbl.split("\n") for lbl in col_labels]
    # Pad each label to header_rows lines
    for ll in label_lines:
        while len(ll) < header_rows:
            ll.append("")

    sep = "-" * (op_width + 2 + (col_width + 3) * len(runs))
    print(sep)
    for row_i in range(header_rows):
        line = f"{'operator' if row_i == 0 else '':<{op_width}}  "
        for ll in label_lines:
            line += f"{ll[row_i]:>{col_width}}   "
        print(line)
    print(sep)

    # Overall row
    def overall_rate(per_op: dict[str, list[bool]]) -> float:
        all_vals = [v for vals in per_op.values() for v in vals]
        return pass_rate(all_vals)

    line = f"{'OVERALL (micro)':<{op_width}}  "
    for meta, per_op in runs:
        r = overall_rate(per_op)
        n = sum(len(v) for v in per_op.values())
        p = sum(sum(v) for v in per_op.values())
        line += f"{r:>{col_width}.3f}   "
    print(line)

    # Macro average
    def macro_avg(per_op: dict[str, list[bool]]) -> float:
        rates = [pass_rate(v) for v in per_op.values() if v]
        return sum(rates) / len(rates) if rates else float("nan")

    line = f"{'macro avg (ops)':<{op_width}}  "
    for meta, per_op in runs:
        r = macro_avg(per_op)
        line += f"{r:>{col_width}.3f}   "
    print(line)
    print(sep)

    # Per-operator rows
    for op in ops:
        line = f"{op:<{op_width}}  "
        for meta, per_op in runs:
            vals = per_op.get(op, [])
            r = pass_rate(vals)
            n = len(vals)
            if n == 0:
                line += f"{'—':>{col_width}}   "
            else:
                cell = f"{r:.3f} ({sum(vals)}/{n})"
                line += f"{cell:>{col_width}}   "
        print(line)

    print(sep)
    print("\nFiles:")
    for p, (meta, _) in zip(paths, runs):
        print(f"  {meta.get('mode','?'):12s}  {p}")


if __name__ == "__main__":
    main()
