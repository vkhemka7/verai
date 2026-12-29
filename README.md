# VerAI — Verilog Bug-Fix Fine-tuning

**VerAI** fine-tunes small LLMs to find and fix hardware bugs in synthesizable Verilog,
using injected mutations as a controlled training/evaluation signal.

---

## Headline Results

| Model | pass@1 (micro) | Notes |
|-------|---------------|-------|
| Base 1.5B (Qwen2.5-Coder-1.5B) | 6.5% (24/372) | Pre-trained only |
| FT 1.5B (600 iters) | **61.8%** (230/372) | +55 pp from fine-tune |
| Base 7B (Qwen2.5-Coder-7B) | 59.9% (223/372) | Pre-trained only |
| FT 7B (200 iters) | 59.9% (223/372) | No improvement yet |
| FT 7B (600 iters) | **71.0%** (264/372) | +11.1 pp from fine-tune |
| Claude Opus 4.8 | **96.0%** (357/372) | Frontier model, API |

**Key finding:** A LoRA fine-tune on an M4 MacBook lifts a 1.5B model from 6.5% → 61.8% —
nearly matching the 7B base model — in under 2 hours of training, with ~$0 compute cost.

![Summary chart](results/summary.png)

---

## Per-Operator Results (7B)

| Operator | Base 7B | FT 7B 600 | Δ | Holdout |
|----------|---------|-----------|---|---------|
| flip_comparison | 38.8% | 31.2% | −7.6 pp | ✓ |
| invert_enable | 43.8% | 56.2% | +12.5 pp | |
| off_by_one_constant | 86.0% | 94.0% | +8.0 pp | |
| remove_reset | 58.5% | 80.5% | +22.0 pp | |
| swap_blocking_nonblocking | 22.2% | 88.9% | +66.7 pp | |
| truncate_bit_width | 61.0% | 89.0% | +28.0 pp | |
| wrong_fsm_next_state | 46.2% | 23.1% | −23.1 pp | ✓ |

Held-out operators (not in any training data) **regressed** after fine-tuning — confirming
the evaluation split is leak-free.

---

## CVDP Benchmark (Out-of-Distribution Validation)

To test whether VerAI fine-tuning generalizes beyond injected bugs, all models were evaluated on
[NVIDIA CVDP](https://huggingface.co/datasets/nvidia/cvdp-benchmark-dataset) — 35 cid016
debugging problems with multi-bug, human-written production RTL and native cocotb testbenches.

| Model | CVDP pass@1 | VerAI pass@1 |
|-------|-------------|--------------|
| FT 1.5B (600 iters) | 0/35 (0.0%) | 230/372 (61.8%) |
| FT 7B 600 (600 iters) | 1/35 (2.9%) | 264/372 (71.0%) |
| Base 7B | 2/35 (5.7%) | 223/372 (59.9%) |
| **Claude Opus 4.8** | **23/35 (65.7%)** | 357/372 (96.0%) |

**Key finding:** Fine-tuning on VerAI's injected bugs does not help on real, human-written RTL bugs.
The 1-problem difference between FT 7B (1/35) and base 7B (2/35) is noise — both score near-zero
and within the ±2.9 pp granularity of this 35-problem sample. CVDP problems involve multiple
interacting bugs in production modules (AXI buses, Montgomery multipliers, image pipelines);
VerAI fine-tuning specializes the model toward simple mutation patterns that don't appear here.

See [`results/cvdp_results.md`](results/cvdp_results.md) for per-problem breakdown and fairness analysis.

---

## Pipeline

```
         Raw Verilog modules (OpenRTLSet)
                    │
           Mutation injection           ← 7 operators, deterministic
                    │
            Differential test          ← iverilog compile + simulation
                    │
          Leakage filter                ← held-out ops excluded from train
                    │
         LoRA fine-tune (mlx-lm)        ← M4 MacBook, 4-bit quantized
                    │
              Eval harness              ← pass@1, per-operator breakdown
```

### Bug injection

Seven mutation operators are applied: five to OpenRTLSet modules for training, all seven to
VerilogEval reference solutions for the test set:

| Operator | What it does |
|----------|-------------|
| `flip_comparison` | `==` ↔ `!=` in expressions |
| `invert_enable` | Flip enable/reset polarity |
| `off_by_one_constant` | ±1 to integer literals |
| `remove_reset` | Delete reset assignments |
| `swap_blocking_nonblocking` | `=` ↔ `<=` in sequential logic |
| `truncate_bit_width` | Narrow a bit-select by one bit |
| `wrong_fsm_next_state` | Change a state transition target |

Two operators (`flip_comparison`, `wrong_fsm_next_state`) are **held out** from all
training data to test generalization to unseen bug patterns.

### Differential testing

Each candidate fix is compiled with iverilog and run against the original testbench.
Failure categories: `no_code`, `compile_fail`, `identical` (copy-paste), `sim_fail`, `pass`.

### Training

| Setting | 7B | 1.5B |
|---------|----|----|
| Base model | Qwen2.5-Coder-7B-Instruct-4bit | Qwen2.5-Coder-1.5B-Instruct-4bit |
| Method | LoRA (mlx-lm) | LoRA (mlx-lm) |
| Rank / layers | 8 / 16 | 8 / 16 |
| Optimizer | Adam, lr=2e-5 | Adam, lr=2e-5 |
| Batch / iters | 2 / 600 | 4 / 600 |
| Training pairs | 7,500 (7,125 train, 375 validation) | 7,500 (7,125 train, 375 validation) |
| Hardware | M4 MacBook (mlx, 4-bit) | M4 MacBook (mlx, 4-bit) |
| Training time (excl. validation) | ~6 hrs | ~40 min |

---

## Honest Limitations

1. **Injected bugs, not real bugs.** All training and test bugs are synthetically injected.
   The CVDP benchmark confirms this matters: fine-tuned models score near-zero on human-written
   bugs despite strong numbers on injected ones (see CVDP section above).

2. **Held-out regression.** Fine-tuning *hurts* performance on the two held-out operators
   (`flip_comparison`: −7.6 pp; `wrong_fsm_next_state`: −23.1 pp). The model overfits to
   trained operator patterns and loses some general reasoning.

3. **Testbench leakage potential.** The eval uses the same testbenches as VerilogEval-Human.
   Models trained on web code may have partial exposure to these modules.

4. **Small training set.** 7,500 pairs across 5 operators. More diverse data and operators
   would improve generalization.

5. **4-bit quantization.** Models run in 4-bit for Apple Silicon compatibility. Full-precision
   training on a cloud GPU may yield higher pass rates.

---

## How to Reproduce

### 1. Setup

```bash
git clone https://github.com/<your-org>/verai.git
cd verai
uv sync  # or: pip install -r requirements.txt
```

Requires iverilog:
```bash
brew install icarus-verilog  # macOS
# apt install iverilog        # Linux
```

### 2. Build the testset (if needed)

```bash
# Download VerilogEval benchmark data, then:
uv run scripts/build_testset.py --out data/testset.jsonl
```

### 3. Run evaluation (any model)

```bash
# Base model (no fine-tuning)
uv run scripts/eval.py \
    --model mlx://mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
    --testset data/testset.jsonl

# Fine-tuned model
uv run scripts/eval.py \
    --model mlx://mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
    --adapter-path adapters/qwen7b-v1-resumed2 \
    --testset data/testset.jsonl

# Frontier API model
export ANTHROPIC_API_KEY=<your-key>
uv run scripts/eval.py --model claude-opus-4-8
```

### 4. Feedback-loop eval (multi-turn retry)

```bash
uv run scripts/eval.py \
    --model mlx://mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
    --adapter-path adapters/qwen7b-v1-resumed2 \
    --feedback errors \
    --max-attempts 3 \
    --load-attempt1 data/runs/<existing_run>.jsonl
```

### 5. CVDP benchmark eval

```bash
# Requires cocotb + Icarus Verilog: uv pip install cocotb cocotb-tools && brew install icarus-verilog
uv run scripts/cvdp_eval.py --mode eval \
    --model mlx://mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
    --adapter-path adapters/qwen7b-v1-resumed2

# Opus 4.8 (set ANTHROPIC_API_KEY in ~/verai/.env)
uv run scripts/cvdp_eval.py --mode eval --model claude-opus-4-8
```

### 6. Train your own adapter

```bash
# Cloud (A100/H100) — see docs/CLOUD.md for full instructions:
python scripts/train_cloud.py --train-file data/train.jsonl --iters 600
```

---

## Repo Structure

```
verai/
├── data/
│   ├── testset.jsonl          ← 372 mutation examples (held-out operators included)
│   ├── runs/                  ← VerAI eval result JSONL files
│   ├── cvdp_runs/             ← CVDP eval result JSON files
│   └── level2_candidates.csv  ← bug-fix commits from Ibex/PicoRV32 (level-2 prep)
├── adapters/
│   ├── qwen7b-v1-resumed2/    ← 7B LoRA adapter (600 iters, best)
│   └── qwen1.5b-v1/           ← 1.5B LoRA adapter (600 iters)
├── verai/
│   ├── model.py               ← unified model interface (mlx + Anthropic + OpenAI)
│   └── sim.py                 ← iverilog simulation harness
├── scripts/
│   ├── eval.py                ← main evaluation script (supports feedback loop)
│   ├── make_summary_chart.py  ← generates results/summary.png
│   ├── train_cloud.py         ← HuggingFace PEFT/TRL training for cloud GPUs
│   └── ...
├── results/
│   ├── summary.png            ← overall + per-operator chart
│   ├── failure_analysis.md   ← analysis of 30 FT 7B 600-iter failures
│   └── cvdp_results.md       ← CVDP benchmark results + fairness analysis
├── docs/
│   └── CLOUD.md               ← step-by-step cloud training guide
└── RESULTS.md                 ← full numerical results table
```

---

## Level-2 Data (Future Work)

`data/level2_candidates.csv` contains 59 real bug-fix commits mined from production RTL:
- **ibex** (lowRISC): 37 candidates, 2023–2026
- **picorv32** (Clifford Wolf): 22 candidates, 2016–2023

Criteria: commit message contains `fix`/`bug`/`issue`, diff touches only `.v`/`.sv` files,
under 30 lines changed. These are real, production RTL bugs — the next step toward more
realistic evaluation.
