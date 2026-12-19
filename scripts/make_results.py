#!/usr/bin/env python3
"""Generate RESULTS.md comparing base vs fine-tuned 1.5B runs.

Usage:
    uv run scripts/make_results.py \
        --base data/runs/<base_run>.jsonl \
        --ft   data/runs/<ft_run>.jsonl  \
        --log  adapters/qwen1.5b-v1/train.log \
        --out  RESULTS.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

_ANSI = re.compile(r"\x1b\[[0-9;]*m")

HOLDOUT_OPS = {"flip_comparison", "wrong_fsm_next_state"}
TRAIN_OPS = {
    "off_by_one_constant", "truncate_bit_width",
    "remove_reset", "invert_enable", "swap_blocking_nonblocking",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_run(path: Path) -> tuple[dict, dict[str, list[bool]], dict[str, dict[str, int]]]:
    meta: dict = {}
    per_op_pass: dict[str, list[bool]] = defaultdict(list)
    per_op_cat: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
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
                per_op_pass[op].append(row.get("passed", False))
                per_op_cat[op][row.get("category", "?")] += 1
    return meta, per_op_pass, per_op_cat


def pass_rate(vals: list[bool]) -> float:
    return sum(vals) / len(vals) if vals else float("nan")


# ---------------------------------------------------------------------------
# Log parsing
# ---------------------------------------------------------------------------

def parse_log(log_path: Path) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    train_pts: list[tuple[int, float]] = []
    val_pts: list[tuple[int, float]] = []
    with log_path.open() as f:
        for raw in f:
            line = _ANSI.sub("", raw).strip()
            m = re.match(r"(\d+)\s+val\s+([\d.]+)", line)
            if m:
                val_pts.append((int(m.group(1)), float(m.group(2))))
                continue
            m = re.match(r"(\d+)\s+([\d.]+)\s*[^\d\s]", line)
            if m:
                train_pts.append((int(m.group(1)), float(m.group(2))))
                continue
            m = re.match(r"(\d+)\s+([\d.]+)\s+\d", line)
            if m:
                train_pts.append((int(m.group(1)), float(m.group(2))))
    return train_pts, val_pts


def extract_config(log_path: Path) -> dict:
    cfg: dict = {}
    with log_path.open() as f:
        for raw in f:
            line = _ANSI.sub("", raw).strip()
            m = re.match(r"model\s+(.+)", line)
            if m: cfg["model"] = m.group(1).strip()
            m = re.match(r"type\s+(.+)", line)
            if m: cfg["type"] = m.group(1).strip()
            m = re.match(r"optimizer\s+(.+)", line)
            if m: cfg["optimizer"] = m.group(1).strip()
            m = re.match(r"batch · iters\s+(.+)", line)
            if m: cfg["batch_iters"] = m.group(1).strip()
            m = re.match(r"max seq\s+(.+)", line)
            if m: cfg["max_seq"] = m.group(1).strip()
    return cfg


# ---------------------------------------------------------------------------
# Table helpers
# ---------------------------------------------------------------------------

FAIL_CATS = ("no_code", "compile_fail", "identical", "sim_fail", "pass")


def cat_counts(per_op_pass: dict, per_op_cat: dict) -> dict[str, int]:
    agg: dict[str, int] = defaultdict(int)
    for op, cats in per_op_cat.items():
        for c, n in cats.items():
            agg[c] += n
    return agg


def format_pct(n, total):
    if total == 0:
        return "0 (0.0%)"
    return f"{n} ({100*n/total:.1f}%)"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--ft", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--out", default="RESULTS.md", type=Path)
    args = parser.parse_args()

    base_meta, base_per_op, base_per_cat = load_run(args.base)
    ft_meta, ft_per_op, ft_per_cat = load_run(args.ft)
    train_pts, val_pts = parse_log(args.log)
    cfg = extract_config(args.log)

    all_ops = sorted(set(base_per_op) | set(ft_per_op))

    def row_stats(per_op):
        all_v = [v for vals in per_op.values() for v in vals]
        n = len(all_v)
        overall = pass_rate(all_v)
        rates = {op: pass_rate(v) for op, v in per_op.items() if v}
        macro = sum(rates.values()) / len(rates) if rates else float("nan")
        return overall, macro, rates, n

    b_overall, b_macro, b_rates, b_n = row_stats(base_per_op)
    f_overall, f_macro, f_rates, f_n = row_stats(ft_per_op)

    b_cats = cat_counts(base_per_op, base_per_cat)
    f_cats = cat_counts(ft_per_op, ft_per_cat)

    final_train_loss = train_pts[-1][1] if train_pts else float("nan")
    final_val_loss = val_pts[-1][1] if val_pts else float("nan")

    base_label = "Base 1.5B"
    ft_label = "FT 1.5B"

    lines = []
    a = lines.append

    a("# VerAI Fine-tune Results: Qwen2.5-Coder-1.5B LoRA")
    a("")
    a("## Overview")
    a("")
    a("| Metric | Base 1.5B | FT 1.5B | Δ |")
    a("|--------|-----------|---------|---|")
    a(f"| pass@1 (micro) | {b_overall:.3f} ({sum(v for vals in base_per_op.values() for v in vals)}/{b_n}) "
      f"| {f_overall:.3f} ({sum(v for vals in ft_per_op.values() for v in vals)}/{f_n}) "
      f"| {f_overall - b_overall:+.3f} |")
    a(f"| pass@1 (macro-avg) | {b_macro:.3f} | {f_macro:.3f} | {f_macro - b_macro:+.3f} |")
    a("")
    a("## Failure Breakdown")
    a("")
    a(f"| Category | {base_label} | {ft_label} |")
    a("|----------|-----------|---------|")
    for cat in FAIL_CATS:
        bc = b_cats.get(cat, 0)
        fc = f_cats.get(cat, 0)
        a(f"| {cat} | {format_pct(bc, b_n)} | {format_pct(fc, f_n)} |")
    a("")
    a("## Per-Operator Results")
    a("")
    a(f"Holdout operators (not in training): **{', '.join(sorted(HOLDOUT_OPS))}**")
    a("")
    a(f"| Operator | Train/Holdout | {base_label} | {ft_label} | Δ |")
    a("|----------|--------------|-----------|---------|---|")
    for op in all_ops:
        tag = "🔒 holdout" if op in HOLDOUT_OPS else "train"
        bv = base_per_op.get(op, [])
        fv = ft_per_op.get(op, [])
        br = pass_rate(bv)
        fr = pass_rate(fv)
        delta = fr - br
        b_str = f"{br:.3f} ({sum(bv)}/{len(bv)})" if bv else "—"
        f_str = f"{fr:.3f} ({sum(fv)}/{len(fv)})" if fv else "—"
        d_str = f"{delta:+.3f}" if bv and fv else "—"
        a(f"| {op} | {tag} | {b_str} | {f_str} | {d_str} |")
    a("")
    a("## Training Configuration")
    a("")
    a("| Setting | Value |")
    a("|---------|-------|")
    a(f"| Model | {cfg.get('model', 'mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit')} |")
    a(f"| Fine-tune type | {cfg.get('type', 'lora · 16 layers · rank 8')} |")
    a(f"| Optimizer | {cfg.get('optimizer', 'adam · lr 2.0e-05')} |")
    a(f"| Batch · iters | {cfg.get('batch_iters', '4 · 2,400')} |")
    a(f"| Max seq length | {cfg.get('max_seq', '2,048')} |")
    a(f"| Mask prompt | Yes |")
    a(f"| Train examples | 3,216 |")
    a(f"| Valid examples | 169 |")
    a(f"| Operator cap | 40% (downsampled off_by_one + truncate_bit_width) |")
    a("")
    a("## Training Losses")
    a("")
    a("| | Loss |")
    a("|--|------|")
    a(f"| Final train loss | {final_train_loss:.4f} |")
    a(f"| Final val loss | {final_val_loss:.4f} |")
    if train_pts:
        a(f"| Initial train loss | {train_pts[0][1]:.4f} (iter {train_pts[0][0]}) |")
    if val_pts:
        a(f"| Initial val loss | {val_pts[0][1]:.4f} (iter {val_pts[0][0]}) |")
    a("")
    a("Loss plot: `results/loss_1.5b.png`")
    a("")
    a("## Notes")
    a("")
    a(f"- Base model run: `{args.base.name}`")
    a(f"- Fine-tuned run: `{args.ft.name}`")
    a(f"- Holdout operators were excluded from all training data to test generalization.")
    a(f"- Training data: 3,385 total examples (after downsampling); 95/5 train/valid split.")

    result = "\n".join(lines) + "\n"
    args.out.write_text(result)
    print(f"Wrote {args.out}")
    print(f"\nOverall: {b_overall:.3f} → {f_overall:.3f} ({f_overall-b_overall:+.3f})")
    print(f"Macro:   {b_macro:.3f} → {f_macro:.3f} ({f_macro-b_macro:+.3f})")


if __name__ == "__main__":
    main()
