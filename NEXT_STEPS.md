# VerAI — Next Steps

## Current Status (2026-12-22)

VerAI is a working end-to-end pipeline: mutation injection → LoRA fine-tune on Apple Silicon →
pass@1 eval with feedback loop → out-of-distribution validation on NVIDIA CVDP.

**What's done:**
- Eval harness: 155 problems, 372 mutation examples (5 trained operators, 2 held out)
- Fine-tuning: FT 1.5B 6.5% → 61.8%; FT 7B 59.9% → 71.0% (600 iters each, M4 MacBook)
- Feedback loop: pass@3 FT 7B = 72.3% (marginal gain — model doesn't use compile errors well)
- Frontier baseline: Opus 4.8 = 96.0% on VerAI
- OOD validation: CVDP 35-problem benchmark — all local models score near-zero (0–5.7%),
  Opus 4.8 = 65.7%. Fine-tuning on injected bugs does not transfer to human-written bugs.

## Open Decision

**Option A — Better training data (more realistic bugs)**

Collect real RTL bug-fix commits (the 59-commit seed in `data/level2_candidates.csv`) and add
human-written bugs to the training mix. The CVDP results make this the clear priority: injected
bugs are too narrow a distribution to generalize from.

Effort: 2–4 weeks. High risk of small dataset (59 commits → maybe 30 clean training examples).
Could supplement with CVDP non-cid016 problems if solutions become available.

**Option B — Build the Level 3 agentic loop**

Add a multi-turn agentic eval: model can read compile errors, run partial simulations, and retry.
Current feedback-loop result (pass@3 = 72.3%) shows the model doesn't exploit error messages
well in a simple retry loop — a proper agent might close more of the gap to Opus.

Effort: 1–2 weeks for harness; value depends on whether the base model can reason about
simulator output. CVDP shows Opus still fails 12/35 hard problems even with one-shot reasoning,
so agentic retry likely helps less than better training data.

**Recommendation:** Option A. The CVDP numbers are the clearest signal: the model has learned
injected-bug patterns, not RTL debugging. More realistic training data is the right lever.

## Commands to Resume

```bash
cd ~/verai

# Check current state
git log --oneline -5
uv run scripts/eval.py --model mlx://mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
    --adapter-path adapters/qwen7b-v1-resumed2 --testset data/testset.jsonl --smoke 5

# Run CVDP eval (baseline sanity check first)
uv run scripts/cvdp_eval.py --mode sanity
uv run scripts/cvdp_eval.py --mode eval \
    --model mlx://mlx-community/Qwen2.5-Coder-7B-Instruct-4bit

# Train new adapter (after adding real-bug data to data/train.jsonl)
uv run -m mlx_lm.lora \
    --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
    --train --data data/ --adapter-path adapters/qwen7b-v2 \
    --iters 600 --batch-size 4 --lora-layers 16

# API key lives in ~/verai/.env (never committed)
```

## Key Files

| File | Purpose |
|------|---------|
| `scripts/eval.py` | Main VerAI eval (LoRA + Opus, feedback loop) |
| `scripts/cvdp_eval.py` | CVDP benchmark eval (cocotb + Icarus) |
| `data/testset.jsonl` | 372 mutation examples |
| `data/level2_candidates.csv` | 59 real bug-fix commits (starting point for Option A) |
| `adapters/qwen7b-v1-resumed2/` | Best 7B adapter (600 iters) |
| `adapters/qwen1.5b-v1/` | Best 1.5B adapter (600 iters) |
| `RESULTS.md` | All numerical results |
| `results/cvdp_results.md` | CVDP per-problem breakdown + fairness analysis |
