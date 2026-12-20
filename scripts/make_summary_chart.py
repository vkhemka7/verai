#!/usr/bin/env python3
"""Generate results/summary.png: overall pass@1 bar chart + per-operator comparison.

Usage:
    uv run scripts/make_summary_chart.py
    uv run scripts/make_summary_chart.py --extra-models "Claude Opus 4.8:0.XXX"
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ---------------------------------------------------------------------------
# Canonical run files and display metadata
# ---------------------------------------------------------------------------

HOLDOUT_OPS = {"flip_comparison", "wrong_fsm_next_state"}

RUN_FILES = {
    "Base 1.5B": "data/runs/20261207T173504Z_mlx___mlx-community_Qwen2.5-Coder-1.5B-Instruct-4bit_1897e9.jsonl",
    "FT 1.5B": "data/runs/20261219T071613Z_mlx___mlx-community_Qwen2.5-Coder-1.5B-Instruct-4bit_fix_7c2b3f.jsonl",
    "Base 7B": "data/runs/20261207T180401Z_mlx___mlx-community_Qwen2.5-Coder-7B-Instruct-4bit_30982d.jsonl",
    "FT 7B\n200 iters": "data/runs/20261220T021412Z_mlx___mlx-community_Qwen2.5-Coder-7B-Instruct-4bit_fix_357716.jsonl",
    "FT 7B\n600 iters": "data/runs/20261220T092122Z_mlx___mlx-community_Qwen2.5-Coder-7B-Instruct-4bit_fix_4d43a2.jsonl",
}

# Models shown in left-panel bar chart (order matters)
LEFT_ORDER = ["Base 1.5B", "FT 1.5B", "Base 7B", "FT 7B\n200 iters", "FT 7B\n600 iters"]

# Colors: gray for base, blue for fine-tuned
BAR_COLORS = {
    "Base 1.5B":       "#9E9E9E",
    "FT 1.5B":         "#64B5F6",
    "Base 7B":         "#757575",
    "FT 7B\n200 iters": "#42A5F5",
    "FT 7B\n600 iters": "#1565C0",
}


def load_run(path: Path) -> tuple[float, dict[str, float], int]:
    """Return (overall_pass_rate, per_op_rate, n_examples)."""
    per_op: dict[str, list[bool]] = defaultdict(list)
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "_meta" in row:
                continue
            op = row.get("operator", "unknown")
            # For multi-attempt runs, use attempt_1_passed for pass@1
            if "attempt_1_passed" in row:
                per_op[op].append(row["attempt_1_passed"])
            else:
                per_op[op].append(row.get("passed", False))
    all_vals = [v for vals in per_op.values() for v in vals]
    n = len(all_vals)
    overall = sum(all_vals) / n if n else 0.0
    per_op_rate = {op: sum(v) / len(v) for op, v in per_op.items() if v}
    return overall, per_op_rate, n


def make_chart(extra_models: list[tuple[str, float]] | None = None, out: Path = Path("results/summary.png")):
    # Load all runs
    overall_rates: dict[str, float] = {}
    per_op_rates: dict[str, dict[str, float]] = {}
    ns: dict[str, int] = {}

    for label, fpath in RUN_FILES.items():
        p = Path(fpath)
        if not p.exists():
            print(f"  WARNING: {fpath} not found, skipping {label}")
            continue
        overall, per_op, n = load_run(p)
        overall_rates[label] = overall
        per_op_rates[label] = per_op
        ns[label] = n

    # --- Build figure ---
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2,
        figsize=(14, 5.5),
        gridspec_kw={"width_ratios": [1, 1.8]},
    )
    fig.patch.set_facecolor("white")

    # -----------------------------------------------------------------------
    # Left panel: overall pass@1 bar chart
    # -----------------------------------------------------------------------
    left_labels = [lbl for lbl in LEFT_ORDER if lbl in overall_rates]
    # Append extra models (frontiers) if provided
    frontier_colors = ["#C62828", "#AD1457", "#4A148C", "#1B5E20"]
    fc_idx = 0
    if extra_models:
        for name, rate in extra_models:
            left_labels.append(name)
            overall_rates[name] = rate
            BAR_COLORS[name] = frontier_colors[fc_idx % len(frontier_colors)]
            fc_idx += 1

    left_vals = [overall_rates[lbl] for lbl in left_labels]
    left_colors = [BAR_COLORS.get(lbl, "#888") for lbl in left_labels]

    # Clean label text (strip newlines for display)
    clean_labels = [lbl.replace("\n", " ") for lbl in left_labels]

    bars = ax_left.bar(
        range(len(left_labels)), left_vals,
        color=left_colors, edgecolor="white", linewidth=0.8, width=0.6,
    )
    for bar, val in zip(bars, left_vals):
        ax_left.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.012,
            f"{val:.1%}",
            ha="center", va="bottom", fontsize=9, fontweight="bold", color="#333",
        )

    ax_left.set_xticks(range(len(left_labels)))
    ax_left.set_xticklabels(clean_labels, fontsize=8.5)
    ax_left.set_ylim(0, 1.0)
    ax_left.set_yticks(np.arange(0, 1.01, 0.2))
    ax_left.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax_left.set_ylabel("pass@1", fontsize=10)
    ax_left.set_title("Overall pass@1", fontsize=11, fontweight="bold", pad=10)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)
    ax_left.axhline(0, color="#ccc", linewidth=0.5)
    ax_left.set_facecolor("#FAFAFA")

    # -----------------------------------------------------------------------
    # Right panel: per-operator bar chart (Base 7B vs FT 7B 600)
    # -----------------------------------------------------------------------
    base7b_key = "Base 7B"
    ft7b_key = "FT 7B\n600 iters"

    if base7b_key not in per_op_rates or ft7b_key not in per_op_rates:
        ax_right.text(0.5, 0.5, "Per-operator data unavailable",
                      ha="center", va="center", transform=ax_right.transAxes)
    else:
        ops = sorted(per_op_rates[base7b_key].keys())
        x = np.arange(len(ops))
        width = 0.35

        base_vals = [per_op_rates[base7b_key].get(op, 0) for op in ops]
        ft_vals = [per_op_rates[ft7b_key].get(op, 0) for op in ops]

        b1 = ax_right.bar(x - width / 2, base_vals, width, color="#757575",
                           edgecolor="white", linewidth=0.6, label="Base 7B")
        b2 = ax_right.bar(x + width / 2, ft_vals, width, color="#1565C0",
                           edgecolor="white", linewidth=0.6, label="FT 7B (600 iters)")

        # Mark held-out operators
        op_labels = []
        for op in ops:
            short = op.replace("_", " ")
            if op in HOLDOUT_OPS:
                short = f"{short} [H]"
            op_labels.append(short)

        ax_right.set_xticks(x)
        ax_right.set_xticklabels(op_labels, fontsize=8, rotation=20, ha="right")
        ax_right.set_ylim(0, 1.15)
        ax_right.set_yticks(np.arange(0, 1.01, 0.2))
        ax_right.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
        ax_right.set_ylabel("pass@1", fontsize=10)
        ax_right.set_title("Per-Operator: Base 7B vs FT 7B (600 iters)", fontsize=11,
                            fontweight="bold", pad=10)
        ax_right.spines["top"].set_visible(False)
        ax_right.spines["right"].set_visible(False)
        ax_right.set_facecolor("#FAFAFA")

        # Add value labels on bars
        for bar, val in zip(b1, base_vals):
            ax_right.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                          f"{val:.0%}", ha="center", va="bottom", fontsize=7.5, color="#444")
        for bar, val in zip(b2, ft_vals):
            ax_right.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                          f"{val:.0%}", ha="center", va="bottom", fontsize=7.5, color="#1565C0",
                          fontweight="bold")

        ax_right.legend(loc="upper left", fontsize=9, framealpha=0.8)

        # Footnote for holdout
        ax_right.text(0.98, 0.97, "[H] = held-out operator (not in training)",
                      transform=ax_right.transAxes, fontsize=7.5, ha="right", va="top",
                      color="#666", style="italic")

    fig.suptitle("VerAI: Verilog Bug-Fix Fine-tuning", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved {out}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extra-models", default="",
        help='Comma-separated "Name:rate" pairs to append, e.g. "Claude Opus 4.8:0.820"',
    )
    parser.add_argument("--out", default="results/summary.png", type=Path)
    args = parser.parse_args()

    extras: list[tuple[str, float]] = []
    if args.extra_models.strip():
        for item in args.extra_models.split(","):
            name, rate_str = item.rsplit(":", 1)
            extras.append((name.strip(), float(rate_str.strip())))

    make_chart(extra_models=extras or None, out=args.out)


if __name__ == "__main__":
    main()
