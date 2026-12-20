#!/usr/bin/env python3
"""
Regenerate RESULTS.md and results/summary.png from all eval runs.

Reads all run files in data/runs/ and builds the comprehensive results doc.

Usage:
    uv run scripts/update_results.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

HOLDOUT_OPS = {"flip_comparison", "wrong_fsm_next_state"}
FAIL_CATS = ("no_code", "compile_fail", "identical", "sim_fail", "pass")


def load_run(path: Path) -> tuple[dict, list[dict]]:
    meta, rows = {}, []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if "_meta" in r:
                meta = r["_meta"]
            else:
                rows.append(r)
    return meta, rows


def pass_rate(vals: list[bool]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def run_stats(rows: list[dict], use_attempt1: bool = False) -> dict:
    """Compute pass rate stats from rows.

    use_attempt1=True uses attempt_1_passed for pass@1 (multi-attempt runs).
    """
    per_op: dict[str, list[bool]] = defaultdict(list)
    per_cat: dict[str, int] = defaultdict(int)
    per_op_cat: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for r in rows:
        op = r.get("operator", "unknown")
        # pass@1
        if use_attempt1 and "attempt_1_passed" in r:
            p1 = r["attempt_1_passed"]
            cat1 = r.get("attempt_1_category", r.get("category"))
        else:
            p1 = r.get("passed", False)
            cat1 = r.get("category", "unknown")

        per_op[op].append(p1)
        per_cat[cat1] += 1
        per_op_cat[op][cat1] += 1

    all_vals = [v for vals in per_op.values() for v in vals]
    n = len(all_vals)
    overall = pass_rate(all_vals)
    per_op_rate = {op: pass_rate(v) for op, v in per_op.items()}
    macro = sum(per_op_rate.values()) / len(per_op_rate) if per_op_rate else 0.0
    return {
        "n": n,
        "overall": overall,
        "macro": macro,
        "per_op": per_op_rate,
        "per_cat": dict(per_cat),
        "per_op_cat": {op: dict(cats) for op, cats in per_op_cat.items()},
    }


def run_stats_best(rows: list[dict]) -> dict:
    """Compute pass rate using best (final) result for multi-attempt runs."""
    per_op: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        op = r.get("operator", "unknown")
        per_op[op].append(r.get("passed", False))
    all_vals = [v for vals in per_op.values() for v in vals]
    n = len(all_vals)
    overall = pass_rate(all_vals)
    per_op_rate = {op: pass_rate(v) for op, v in per_op.items()}
    macro = sum(per_op_rate.values()) / len(per_op_rate) if per_op_rate else 0.0
    return {"n": n, "overall": overall, "macro": macro, "per_op": per_op_rate}


# ---------------------------------------------------------------------------
# Known run files and display names
# ---------------------------------------------------------------------------

KNOWN_RUNS = {
    "base_1.5b": {
        "file": "data/runs/20261207T173504Z_mlx___mlx-community_Qwen2.5-Coder-1.5B-Instruct-4bit_1897e9.jsonl",
        "label": "Base 1.5B",
        "group": "1.5B",
    },
    "ft_1.5b": {
        "file": "data/runs/20261219T071613Z_mlx___mlx-community_Qwen2.5-Coder-1.5B-Instruct-4bit_fix_7c2b3f.jsonl",
        "label": "FT 1.5B (600 iters)",
        "group": "1.5B",
    },
    "base_7b": {
        "file": "data/runs/20261207T180401Z_mlx___mlx-community_Qwen2.5-Coder-7B-Instruct-4bit_30982d.jsonl",
        "label": "Base 7B",
        "group": "7B",
    },
    "ft_7b_200": {
        "file": "data/runs/20261220T021412Z_mlx___mlx-community_Qwen2.5-Coder-7B-Instruct-4bit_fix_357716.jsonl",
        "label": "FT 7B (200 iters)",
        "group": "7B",
    },
    "ft_7b_600": {
        "file": "data/runs/20261220T092122Z_mlx___mlx-community_Qwen2.5-Coder-7B-Instruct-4bit_fix_4d43a2.jsonl",
        "label": "FT 7B (600 iters)",
        "group": "7B",
    },
}


def find_feedback_runs(runs_dir: Path) -> dict[str, Path]:
    """Find feedback-mode run files by their metadata."""
    result: dict[str, Path] = {}
    for f in runs_dir.glob("*.jsonl"):
        try:
            with f.open() as fh:
                first = json.loads(fh.readline())
            if "_meta" not in first:
                continue
            meta = first["_meta"]
            feedback = meta.get("feedback", "none")
            adapter = meta.get("adapter_path", "") or ""
            model = meta.get("model", "")
            load1 = meta.get("load_attempt1") or ""

            if feedback == "none":
                continue

            if "claude-opus" in model:
                continue

            # Identify model type
            if "1.5B" in model:
                model_key = "ft_1.5b" if adapter else "base_1.5b"
            elif "7B" in model:
                if "qwen7b-v1-resumed2" in adapter:
                    model_key = "ft_7b_600"
                elif adapter:
                    model_key = "ft_7b_other"
                else:
                    model_key = "base_7b"
            else:
                continue

            key = f"{model_key}__{feedback}"
            # Keep the most recent file for each key
            if key not in result or f.stat().st_mtime > result[key].stat().st_mtime:
                result[key] = f
        except Exception:
            continue
    return result


def find_opus_run(runs_dir: Path) -> Path | None:
    """Find the most complete Claude Opus 4.8 run."""
    best = None
    best_n = 0
    for f in runs_dir.glob("*claude-opus-4-8*.jsonl"):
        try:
            with f.open() as fh:
                rows = [json.loads(l) for l in fh if l.strip() and "_meta" not in l]
            if len(rows) > best_n:
                best_n = len(rows)
                best = f
        except Exception:
            continue
    return best


def fmt_rate(r: float, n: int | None = None) -> str:
    if n is not None:
        passed = round(r * n)
        return f"{r:.3f} ({passed}/{n})"
    return f"{r:.3f}"


def fmt_pct(c: int, n: int) -> str:
    return f"{c} ({100*c/n:.1f}%)" if n else "0"


def main():
    runs_dir = Path("data/runs")

    # Load all known base runs
    model_data: dict[str, tuple[dict, list[dict]]] = {}
    for key, info in KNOWN_RUNS.items():
        p = Path(info["file"])
        if p.exists():
            meta, rows = load_run(p)
            model_data[key] = (meta, rows)
        else:
            print(f"  Warning: {info['file']} not found, skipping {key}")

    # Load feedback runs
    feedback_runs = find_feedback_runs(runs_dir)
    feedback_data: dict[str, tuple[dict, list[dict]]] = {}
    for key, path in feedback_runs.items():
        meta, rows = load_run(path)
        # Only use complete runs (372 rows) or note partial
        feedback_data[key] = (meta, rows)
        print(f"  Feedback run {key}: {len(rows)}/372 rows")

    # Load Opus 4.8
    opus_path = find_opus_run(runs_dir)
    opus_data: tuple[dict, list[dict]] | None = None
    if opus_path:
        opus_meta, opus_rows = load_run(opus_path)
        opus_data = (opus_meta, opus_rows)
        print(f"  Opus 4.8: {len(opus_rows)}/372 rows")

    # Compute stats for all models
    stats: dict[str, dict] = {}
    for key, (meta, rows) in model_data.items():
        stats[key] = run_stats(rows)

    if opus_data:
        stats["opus_4.8"] = run_stats(opus_data[1])

    # Build RESULTS.md
    all_ops = sorted(HOLDOUT_OPS | {
        "invert_enable", "off_by_one_constant", "remove_reset",
        "swap_blocking_nonblocking", "truncate_bit_width"
    })

    lines: list[str] = []
    a = lines.append

    a("# VerAI Fine-tune Results")
    a("")
    a("## Summary (all models, pass@1 micro)")
    a("")

    summary_rows = [
        ("Base 1.5B", stats.get("base_1.5b", {})),
        ("FT 1.5B (600 iters)", stats.get("ft_1.5b", {})),
        ("Base 7B", stats.get("base_7b", {})),
        ("FT 7B (200 iters)", stats.get("ft_7b_200", {})),
        ("FT 7B (600 iters)", stats.get("ft_7b_600", {})),
    ]
    if opus_data:
        s = stats["opus_4.8"]
        n = s["n"]
        label = f"Claude Opus 4.8 ({n}/372)"
        summary_rows.append((label, s))

    a("| Model | pass@1 (micro) | pass@1 (macro) |")
    a("|-------|---------------|----------------|")
    for label, s in summary_rows:
        if not s:
            continue
        a(f"| {label} | {fmt_rate(s['overall'], s['n'])} | {s['macro']:.3f} |")

    a("")
    a("---")
    a("")

    # -------------------------------------------------------------------
    # Feedback loop results
    # -------------------------------------------------------------------
    a("# Feedback-Loop Results (FT 7B 600-iter)")
    a("")
    a("> **Note:** `errors+mismatch` mode gives the model the number of mismatched simulation")
    a("> output vectors — this is **testbench information** and is NOT comparable to plain pass@1.")
    a("")

    # Build feedback table
    fb_key_map = {
        "ft_7b_600__errors": ("errors", "FT 7B 600"),
        "ft_7b_600__errors+mismatch": ("errors+mismatch ⚠️", "FT 7B 600"),
        "base_7b__errors": ("errors", "Base 7B"),
        "ft_1.5b__errors": ("errors", "FT 1.5B"),
    }

    a("| Model | Feedback | pass@1 | pass@3 | Δ improvement |")
    a("|-------|----------|--------|--------|--------------|")

    # Add FT 7B 600 pass@1 baseline from known run
    if "ft_7b_600" in stats:
        s = stats["ft_7b_600"]
        a(f"| FT 7B (600 iters) | none (baseline) | {fmt_rate(s['overall'], s['n'])} | — | — |")
    if "base_7b" in stats:
        s = stats["base_7b"]
        a(f"| Base 7B | none (baseline) | {fmt_rate(s['overall'], s['n'])} | — | — |")
    if "ft_1.5b" in stats:
        s = stats["ft_1.5b"]
        a(f"| FT 1.5B (600 iters) | none (baseline) | {fmt_rate(s['overall'], s['n'])} | — | — |")

    for fbkey, (fb_label, model_label) in fb_key_map.items():
        if fbkey not in feedback_data:
            a(f"| {model_label} | {fb_label} | (pending) | (pending) | — |")
            continue
        meta, rows = feedback_data[fbkey]
        n = len(rows)
        p1_vals = [r.get("attempt_1_passed", r.get("passed")) for r in rows]
        best_vals = [r.get("passed") for r in rows]
        p1 = sum(p1_vals) / n if n else 0.0
        best = sum(best_vals) / n if n else 0.0
        note = f"(partial {n}/372)" if n < 372 else ""
        a(f"| {model_label} {note} | {fb_label} | {p1:.3f} | {best:.3f} | {best-p1:+.3f} |")

    a("")

    # Per-operator feedback results
    a("## Per-Operator Feedback Results")
    a("")
    for fbkey in ["ft_7b_600__errors", "ft_7b_600__errors+mismatch"]:
        if fbkey not in feedback_data:
            continue
        meta, rows = feedback_data[fbkey]
        fb = meta.get("feedback", "?")
        n = len(rows)
        a(f"### FT 7B 600-iter + feedback={fb} ({n}/372 examples)")
        a("")
        a("| Operator | Holdout | pass@1 | pass@3 | Δ |")
        a("|----------|---------|--------|--------|---|")
        per_op_p1: dict[str, list] = defaultdict(list)
        per_op_best: dict[str, list] = defaultdict(list)
        for r in rows:
            op = r.get("operator", "?")
            per_op_p1[op].append(r.get("attempt_1_passed", r.get("passed")))
            per_op_best[op].append(r.get("passed"))
        for op in all_ops:
            if op not in per_op_p1:
                continue
            v1 = per_op_p1[op]
            vb = per_op_best[op]
            p1 = pass_rate(v1)
            pb = pass_rate(vb)
            tag = "✓" if op in HOLDOUT_OPS else ""
            a(f"| {op} ({len(v1)}) | {tag} | {p1:.3f} | {pb:.3f} | {pb-p1:+.3f} |")
        a("")

    # -------------------------------------------------------------------
    # Frontier comparison
    # -------------------------------------------------------------------
    if opus_data:
        a("---")
        a("")
        a("# Frontier Model Comparison")
        a("")
        opus_meta, opus_rows = opus_data
        opus_n = len(opus_rows)
        note = f"({opus_n}/372, partial)" if opus_n < 372 else ""
        a(f"## Claude Opus 4.8 {note}")
        a("")
        s = stats["opus_4.8"]
        a(f"- **pass@1 (micro):** {fmt_rate(s['overall'], s['n'])}")
        a(f"- **pass@1 (macro):** {s['macro']:.3f}")
        a("")
        a("| Operator | Base 7B | FT 7B 600 | Claude Opus 4.8 |")
        a("|----------|---------|-----------|-----------------|")
        base7b_s = stats.get("base_7b", {})
        ft7b_s = stats.get("ft_7b_600", {})
        for op in all_ops:
            b7 = base7b_s.get("per_op", {}).get(op, float("nan"))
            ft7 = ft7b_s.get("per_op", {}).get(op, float("nan"))
            op4 = s.get("per_op", {}).get(op, float("nan"))
            tag = " 🔒" if op in HOLDOUT_OPS else ""
            a(f"| {op}{tag} | {b7:.3f} | {ft7:.3f} | {op4:.3f} |")
        a("")

    # -------------------------------------------------------------------
    # 7B per-operator (original table, unchanged)
    # -------------------------------------------------------------------
    a("---")
    a("")
    a("# Qwen2.5-Coder-7B Results (pass@1)")
    a("")
    a("## 7B Per-Operator Results")
    a("")
    a(f"Holdout operators (not in training): **{', '.join(sorted(HOLDOUT_OPS))}**")
    a("")
    a("| Operator | Train/Holdout | Base 7B | FT 7B (200 iters) | FT 7B (600 iters) | Δ vs base |")
    a("|----------|--------------|---------|-------------------|-------------------|-----------|")

    b7 = stats.get("base_7b", {}).get("per_op", {})
    ft200 = stats.get("ft_7b_200", {}).get("per_op", {})
    ft600 = stats.get("ft_7b_600", {}).get("per_op", {})
    for op in all_ops:
        tag = "🔒 holdout" if op in HOLDOUT_OPS else "train"
        # Get n from base 7b (should be same across runs)
        from_rows = model_data.get("base_7b", (None, []))[1]
        op_n = sum(1 for r in from_rows if r.get("operator") == op)
        b = b7.get(op, float("nan"))
        f2 = ft200.get(op, float("nan"))
        f6 = ft600.get(op, float("nan"))
        delta = f6 - b if not (isinstance(b, float) and b != b) and not (isinstance(f6, float) and f6 != f6) else float("nan")
        b_n = round(b * op_n) if op_n else 0
        f2_n = round(f2 * op_n) if op_n else 0
        f6_n = round(f6 * op_n) if op_n else 0
        a(f"| {op} ({op_n}) | {tag} "
          f"| {b:.3f} ({b_n}/{op_n}) "
          f"| {f2:.3f} ({f2_n}/{op_n}) "
          f"| {f6:.3f} ({f6_n}/{op_n}) "
          f"| {delta:+.3f} |")
    a("")

    # Write out
    out = Path("RESULTS.md")
    out.write_text("\n".join(lines) + "\n")
    print(f"Written {out}")

    # Regenerate chart with Opus if available
    if opus_data and stats["opus_4.8"]["n"] >= 300:
        from scripts.make_summary_chart import make_chart
        opus_rate = stats["opus_4.8"]["overall"]
        make_chart(
            extra_models=[("Claude Opus 4.8", opus_rate)],
            out=Path("results/summary.png")
        )
        print("Updated results/summary.png with Opus 4.8")


if __name__ == "__main__":
    main()
