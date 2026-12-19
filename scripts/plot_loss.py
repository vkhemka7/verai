#!/usr/bin/env python3
"""Parse mlx_lm.lora training log and save a train/val loss plot.

Usage:
    uv run scripts/plot_loss.py adapters/qwen1.5b-v1/train.log --out results/loss_1.5b.png
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# Strip ANSI escape codes
_ANSI = re.compile(r"\x1b\[[0-9;]*m")

def strip_ansi(s: str) -> str:
    return _ANSI.sub("", s)


def parse_log(log_path: Path) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Return (train_points, val_points) as list of (iter, loss)."""
    train_pts: list[tuple[int, float]] = []
    val_pts: list[tuple[int, float]] = []

    with log_path.open() as f:
        for raw_line in f:
            line = strip_ansi(raw_line).strip()
            if not line:
                continue

            # Validation line: "   1    val 0.079    377.26s"
            m = re.match(r"(\d+)\s+val\s+([\d.]+)", line)
            if m:
                val_pts.append((int(m.group(1)), float(m.group(2))))
                continue

            # Training loss line: "  10    0.031 ▼       50     11.1k"
            # or with up arrow: "  20    0.028 ▲       52     22.3k"
            # The arrow is a unicode char; match anything after the float
            m = re.match(r"(\d+)\s+([\d.]+)\s*[^\d\s]", line)
            if m:
                train_pts.append((int(m.group(1)), float(m.group(2))))
                continue

            # Plain training line without arrow: "  10    0.031       50     11.1k"
            m = re.match(r"(\d+)\s+([\d.]+)\s+\d", line)
            if m:
                # Avoid matching val lines captured above
                train_pts.append((int(m.group(1)), float(m.group(2))))

    return train_pts, val_pts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="Train log file")
    parser.add_argument("--out", type=Path, default=Path("results/loss_1.5b.png"))
    args = parser.parse_args()

    train_pts, val_pts = parse_log(args.log)
    if not train_pts and not val_pts:
        print("No data points found in log.", file=sys.stderr)
        sys.exit(1)

    print(f"Train points: {len(train_pts)}, Val points: {len(val_pts)}")
    if train_pts:
        print(f"  Train loss range: {min(l for _,l in train_pts):.4f} – {max(l for _,l in train_pts):.4f}")
    if val_pts:
        print(f"  Val   loss range: {min(l for _,l in val_pts):.4f} – {max(l for _,l in val_pts):.4f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))

    if train_pts:
        tx, ty = zip(*train_pts)
        ax.plot(tx, ty, label="Train loss", color="#2563eb", linewidth=1.4, alpha=0.85)

    if val_pts:
        vx, vy = zip(*val_pts)
        ax.plot(vx, vy, label="Val loss", color="#dc2626", linewidth=2.0,
                marker="o", markersize=5)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title("Qwen2.5-Coder-1.5B LoRA fine-tune — train/val loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
