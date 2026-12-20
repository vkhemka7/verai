# VerAI Fine-tune Results

## Summary (all models, pass@1 micro)

| Model | pass@1 (micro) | pass@1 (macro) |
|-------|---------------|----------------|
| Base 1.5B | 0.065 (24/372) | 0.048 |
| FT 1.5B (600 iters) | 0.618 (230/372) | 0.605 |
| Base 7B | 0.599 (223/372) | 0.509 |
| FT 7B (200 iters) | 0.599 (223/372) | 0.434 |
| FT 7B (600 iters) | 0.710 (264/372) | 0.661 |

---

# Qwen2.5-Coder-7B Results

## 7B Overview

| Metric | Base 7B | FT 7B (200 iters) | FT 7B (600 iters) | Δ vs base |
|--------|---------|-------------------|-------------------|-----------|
| pass@1 (micro) | 0.599 (223/372) | 0.599 (223/372) | 0.710 (264/372) | +0.111 |
| pass@1 (macro-avg) | 0.509 | 0.434 | 0.661 | +0.152 |

## 7B Failure Breakdown

| Category | Base 7B | FT 7B (200 iters) | FT 7B (600 iters) |
|----------|---------|-------------------|-------------------|
| no_code | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| compile_fail | 15 (4.0%) | 0 (0.0%) | 2 (0.5%) |
| identical | 11 (3.0%) | 131 (35.2%) | 56 (15.1%) |
| sim_fail | 123 (33.1%) | 18 (4.8%) | 50 (13.4%) |
| pass | 223 (59.9%) | 223 (59.9%) | 264 (71.0%) |

## 7B Per-Operator Results

| Operator | Base 7B | FT 7B (200 iters) | FT 7B (600 iters) | Δ vs base |
|----------|---------|-------------------|-------------------|-----------|
| flip_comparison (80) | 0.388 (31/80) | 0.075 (6/80) | 0.312 (25/80) | −0.076 |
| invert_enable (16) | 0.438 (7/16) | 0.000 (0/16) | 0.562 (9/16) | +0.125 |
| off_by_one_constant (100) | 0.860 (86/100) | 0.900 (90/100) | 0.940 (94/100) | +0.080 |
| remove_reset (41) | 0.585 (24/41) | 0.902 (37/41) | 0.805 (33/41) | +0.220 |
| swap_blocking_nonblocking (9) | 0.222 (2/9) | 0.222 (2/9) | 0.889 (8/9) | +0.667 |
| truncate_bit_width (100) | 0.610 (61/100) | 0.860 (86/100) | 0.890 (89/100) | +0.280 |
| wrong_fsm_next_state (26) | 0.462 (12/26) | 0.077 (2/26) | 0.231 (6/26) | −0.231 |

---

# Qwen2.5-Coder-1.5B Results

## 1.5B Overview

| Metric | Base 1.5B | FT 1.5B | Δ |
|--------|-----------|---------|---|
| pass@1 (micro) | 0.065 (24/372) | 0.618 (230/372) | +0.554 |
| pass@1 (macro-avg) | 0.048 | 0.605 | +0.557 |

## 1.5B Failure Breakdown

| Category | Base 1.5B | FT 1.5B |
|----------|-----------|---------|
| no_code | 1 (0.3%) | 0 (0.0%) |
| compile_fail | 62 (16.7%) | 4 (1.1%) |
| identical | 176 (47.3%) | 98 (26.3%) |
| sim_fail | 109 (29.3%) | 40 (10.8%) |
| pass | 24 (6.5%) | 230 (61.8%) |

## 1.5B Per-Operator Results

Holdout operators (not in training): **flip_comparison, wrong_fsm_next_state**

| Operator | Train/Holdout | Base 1.5B | FT 1.5B | Δ |
|----------|--------------|-----------|---------|---|
| flip_comparison | 🔒 holdout | 0.013 (1/80) | 0.025 (2/80) | +0.013 |
| invert_enable | train | 0.062 (1/16) | 0.875 (14/16) | +0.812 |
| off_by_one_constant | train | 0.090 (9/100) | 0.850 (85/100) | +0.760 |
| remove_reset | train | 0.073 (3/41) | 0.878 (36/41) | +0.805 |
| swap_blocking_nonblocking | train | 0.000 (0/9) | 0.556 (5/9) | +0.556 |
| truncate_bit_width | train | 0.100 (10/100) | 0.820 (82/100) | +0.720 |
| wrong_fsm_next_state | 🔒 holdout | 0.000 (0/26) | 0.231 (6/26) | +0.231 |

## 1.5B Training Configuration

| Setting | Value |
|---------|-------|
| Model | mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit |
| Fine-tune type | lora · 16 layers · rank 8 |
| Optimizer | adam · lr 2.0e-05 |
| Batch · iters | 4 · 600 |
| Max seq length | 2,048 |
| Mask prompt | Yes |
| Train examples | 3,216 |
| Valid examples | 169 |
| Operator cap | 40% (downsampled off_by_one + truncate_bit_width) |

## 1.5B Training Losses

| | Loss |
|--|------|
| Final train loss | 0.0010 |
| Final val loss | 0.0040 |
| Initial train loss | 0.0310 (iter 10) |
| Initial val loss | 0.0790 (iter 1) |

Loss plot: `results/loss_1.5b.png`

## 1.5B Notes

- Base model run: `20261207T173504Z_mlx___mlx-community_Qwen2.5-Coder-1.5B-Instruct-4bit_1897e9.jsonl`
- Fine-tuned run: `20261219T071613Z_mlx___mlx-community_Qwen2.5-Coder-1.5B-Instruct-4bit_fix_7c2b3f.jsonl`
- Holdout operators were excluded from all training data to test generalization.
- Training data: 3,385 total examples (after downsampling); 95/5 train/valid split.
