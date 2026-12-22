# VerAI Fine-tune Results

---

## CVDP Benchmark (cid016 Debugging, 35 problems)

| Model | CVDP pass@1 | VerAI pass@1 |
|-------|-------------|--------------|
| FT 1.5B (qwen1.5b-v1) | 0.0% (0/35) | 61.8% (230/372) |
| FT 7B 600 (qwen7b-v1-resumed2) | 2.9% (1/35) | 71.0% (264/372) |
| Base 7B | 5.7% (2/35) | 59.9% (223/372) |
| Claude Opus 4.8 | **65.7% (23/35)** | 96.0% (357/372) |

Fine-tuning on VerAI does not transfer to CVDP. FT 7B 600 (71% on VerAI) drops to 2.9% on CVDP — below the base model (5.7%). CVDP problems are production-grade RTL with multiple interacting bugs; VerAI uses single-site mutation bugs. See `results/cvdp_results.md` for per-problem breakdown and fairness analysis.

---

## Summary (all models, pass@1 micro)

| Model | pass@1 (micro) | pass@1 (macro) |
|-------|---------------|----------------|
| Base 1.5B | 0.065 (24/372) | 0.048 |
| FT 1.5B (600 iters) | 0.618 (230/372) | 0.605 |
| Base 7B | 0.599 (223/372) | 0.509 |
| FT 7B (200 iters) | 0.599 (223/372) | 0.434 |
| FT 7B (600 iters) | 0.710 (264/372) | 0.661 |
| Claude Opus 4.8 (372/372) | 0.960 (357/372) | 0.943 |

---

# Fair Comparison: Trained vs. Held-Out Operators

Operators `flip_comparison` and `wrong_fsm_next_state` were **excluded from all training data**.
They appear in the test set to measure generalization. The two columns below show performance
on trained operators vs. these unseen ones — a split that matters more than the headline number.

Trained operators (n=266): `invert_enable`, `off_by_one_constant`, `remove_reset`, `swap_blocking_nonblocking`, `truncate_bit_width`
Held-out operators (n=106): `flip_comparison`, `wrong_fsm_next_state`

| Model | Overall (372) | Trained ops (266) | Held-out ops (106) |
|-------|--------------|-------------------|---------------------|
| Claude Opus 4.8 | **96.0%** (357/372) | **97.4%** (259/266) | **92.5%** (98/106) |
| FT 7B (600 iters) | 71.0% (264/372) | **87.6%** (233/266) | 29.2% (31/106) |
| Base 7B | 59.9% (223/372) | 67.7% (180/266) | 40.6% (43/106) |

**What this shows:**

- Fine-tuning on 5 operators **works well** on those operators: FT 7B goes from 67.7% → 87.6% (+19.9 pp).
- Fine-tuning **hurts** generalization to unseen operators: FT 7B drops from 40.6% → 29.2% (−11.4 pp) vs. base.
  The model specializes and partially forgets how to reason about unfamiliar bug patterns.
- Opus 4.8 solves 92.5% of held-out operators without any task-specific training, confirming
  that the held-out operators are solvable — the FT model's regression is real, not noise.
- **The gap to frontier is large**: FT 7B lags Opus 4.8 by 25 pp overall, 42 pp on held-out operators.
  Fine-tuning on more diverse operators, or mixing in general reasoning examples, would likely help.

---

# Feedback-Loop Results (FT 7B 600-iter)

> **Note:** `errors+mismatch` mode gives the model the number of mismatched simulation
> output vectors — this is **testbench information** and is NOT comparable to plain pass@1.

| Model | Feedback | pass@1 | pass@3 | Δ improvement |
|-------|----------|--------|--------|--------------|
| FT 7B (600 iters) | none (baseline) | 0.710 (264/372) | — | — |
| Base 7B | none (baseline) | 0.599 (223/372) | — | — |
| FT 1.5B (600 iters) | none (baseline) | 0.618 (230/372) | — | — |
| FT 7B 600  | errors | 0.710 | 0.723 | +0.013 |
| FT 7B 600  | errors+mismatch ⚠️ | 0.710 | 0.726 | +0.016 |
| Base 7B  | errors | 0.599 | 0.605 | +0.005 |
| FT 1.5B  | errors | 0.618 | 0.621 | +0.003 |

## Per-Operator Feedback Results

### FT 7B 600-iter + feedback=errors (372/372 examples)

| Operator | Holdout | pass@1 | pass@3 | Δ |
|----------|---------|--------|--------|---|
| flip_comparison (80) | ✓ | 0.312 | 0.312 | +0.000 |
| invert_enable (16) |  | 0.562 | 0.625 | +0.062 |
| off_by_one_constant (100) |  | 0.940 | 0.950 | +0.010 |
| remove_reset (41) |  | 0.805 | 0.829 | +0.024 |
| swap_blocking_nonblocking (9) |  | 0.889 | 0.889 | +0.000 |
| truncate_bit_width (100) |  | 0.890 | 0.890 | +0.000 |
| wrong_fsm_next_state (26) | ✓ | 0.231 | 0.308 | +0.077 |

### FT 7B 600-iter + feedback=errors+mismatch (372/372 examples)

| Operator | Holdout | pass@1 | pass@3 | Δ |
|----------|---------|--------|--------|---|
| flip_comparison (80) | ✓ | 0.312 | 0.325 | +0.013 |
| invert_enable (16) |  | 0.562 | 0.625 | +0.062 |
| off_by_one_constant (100) |  | 0.940 | 0.950 | +0.010 |
| remove_reset (41) |  | 0.805 | 0.829 | +0.024 |
| swap_blocking_nonblocking (9) |  | 0.889 | 0.889 | +0.000 |
| truncate_bit_width (100) |  | 0.890 | 0.890 | +0.000 |
| wrong_fsm_next_state (26) | ✓ | 0.231 | 0.308 | +0.077 |

---

# Frontier Model Comparison

## Claude Opus 4.8 

- **pass@1 (micro):** 0.960 (357/372)
- **pass@1 (macro):** 0.943

| Operator | Base 7B | FT 7B 600 | Claude Opus 4.8 |
|----------|---------|-----------|-----------------|
| flip_comparison 🔒 | 0.388 | 0.312 | 0.938 |
| invert_enable | 0.438 | 0.562 | 0.938 |
| off_by_one_constant | 0.860 | 0.940 | 0.970 |
| remove_reset | 0.585 | 0.805 | 1.000 |
| swap_blocking_nonblocking | 0.222 | 0.889 | 0.889 |
| truncate_bit_width | 0.610 | 0.890 | 0.980 |
| wrong_fsm_next_state 🔒 | 0.462 | 0.231 | 0.885 |

---

# Qwen2.5-Coder-7B Results (pass@1)

## 7B Per-Operator Results

Holdout operators (not in training): **flip_comparison, wrong_fsm_next_state**

| Operator | Train/Holdout | Base 7B | FT 7B (200 iters) | FT 7B (600 iters) | Δ vs base |
|----------|--------------|---------|-------------------|-------------------|-----------|
| flip_comparison (80) | 🔒 holdout | 0.388 (31/80) | 0.075 (6/80) | 0.312 (25/80) | -0.075 |
| invert_enable (16) | train | 0.438 (7/16) | 0.000 (0/16) | 0.562 (9/16) | +0.125 |
| off_by_one_constant (100) | train | 0.860 (86/100) | 0.900 (90/100) | 0.940 (94/100) | +0.080 |
| remove_reset (41) | train | 0.585 (24/41) | 0.902 (37/41) | 0.805 (33/41) | +0.220 |
| swap_blocking_nonblocking (9) | train | 0.222 (2/9) | 0.222 (2/9) | 0.889 (8/9) | +0.667 |
| truncate_bit_width (100) | train | 0.610 (61/100) | 0.860 (86/100) | 0.890 (89/100) | +0.280 |
| wrong_fsm_next_state (26) | 🔒 holdout | 0.462 (12/26) | 0.077 (2/26) | 0.231 (6/26) | -0.231 |

