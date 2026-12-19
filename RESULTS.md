# VerAI Fine-tune Results: Qwen2.5-Coder-1.5B LoRA

## Overview

| Metric | Base 1.5B | FT 1.5B | Δ |
|--------|-----------|---------|---|
| pass@1 (micro) | 0.065 (24/372) | 0.618 (230/372) | +0.554 |
| pass@1 (macro-avg) | 0.048 | 0.605 | +0.557 |

## Failure Breakdown

| Category | Base 1.5B | FT 1.5B |
|----------|-----------|---------|
| no_code | 1 (0.3%) | 0 (0.0%) |
| compile_fail | 62 (16.7%) | 4 (1.1%) |
| identical | 176 (47.3%) | 98 (26.3%) |
| sim_fail | 109 (29.3%) | 40 (10.8%) |
| pass | 24 (6.5%) | 230 (61.8%) |

## Per-Operator Results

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

## Training Configuration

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

## Training Losses

| | Loss |
|--|------|
| Final train loss | 0.0010 |
| Final val loss | 0.0040 |
| Initial train loss | 0.0310 (iter 10) |
| Initial val loss | 0.0790 (iter 1) |

Loss plot: `results/loss_1.5b.png`

## Notes

- Base model run: `20261207T173504Z_mlx___mlx-community_Qwen2.5-Coder-1.5B-Instruct-4bit_1897e9.jsonl`
- Fine-tuned run: `20261219T071613Z_mlx___mlx-community_Qwen2.5-Coder-1.5B-Instruct-4bit_fix_7c2b3f.jsonl`
- Holdout operators were excluded from all training data to test generalization.
- Training data: 3,385 total examples (after downsampling); 95/5 train/valid split.
