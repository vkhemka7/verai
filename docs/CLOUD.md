# Cloud Training on a Rented A100/H100

This guide walks through renting a GPU, running `scripts/train_cloud.py`, and
bringing the resulting adapter back to your MacBook for local evaluation with mlx-lm.

---

## 1. Prerequisites

| Requirement | Why |
|-------------|-----|
| CUDA 12.x GPU instance (A100 or H100 recommended) | bf16 + Flash Attention |
| ~80 GB GPU VRAM (A100 80GB or H100 80GB) | 7B model in bf16 fits with LoRA |
| Python ≥ 3.10 | TRL/PEFT |
| ~20 GB disk for model + adapter checkpoints | |

**Recommended providers:** Lambda Labs, Vast.ai, RunPod, or any cloud with an A100 80GB or H100 instance.

---

## 2. Spin Up an Instance

```bash
# Example: Lambda Labs CLI (replace with your provider's command)
lambda instances launch --instance-type gpu.1xa100 --region us-west-2
```

SSH into the instance:
```bash
ssh ubuntu@<your-instance-ip>
```

---

## 3. Set Up the Environment

```bash
# Clone the repo
git clone https://github.com/<your-org>/verai.git
cd verai

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets peft trl accelerate bitsandbytes
pip install flash-attn --no-build-isolation  # optional but recommended for speed
```

---

## 4. Upload Training Data

From your MacBook, copy the training/validation files to the cloud instance:

```bash
# On your MacBook
scp data/train.jsonl data/valid.jsonl ubuntu@<your-instance-ip>:~/verai/data/
```

Alternatively, if you're using a shared volume or S3, adjust paths accordingly.

---

## 5. Run Training

```bash
cd ~/verai

# Full 600-iter fine-tune matching the local LoRA setup
python scripts/train_cloud.py \
    --train-file data/train.jsonl \
    --valid-file data/valid.jsonl \
    --output-dir adapters/cloud_ft \
    --model-name Qwen/Qwen2.5-Coder-7B-Instruct \
    --iters 600 \
    --batch-size 4 \
    --lr 2e-5 \
    --max-seq-length 4096 \
    --save-steps 50
```

**Expected time:** ~30-45 minutes on an A100 80GB.

**Checkpoint layout after training:**

```
adapters/cloud_ft/
├── checkpoint-50/
├── checkpoint-100/
├── ...
├── checkpoint-600/
└── final_adapter/
    ├── adapter_config.json
    ├── adapter_model.safetensors
    └── tokenizer files
```

---

## 6. Download the Adapter

From your MacBook:

```bash
# Download the final adapter only (small — ~20MB for rank-8 LoRA)
scp -r ubuntu@<your-instance-ip>:~/verai/adapters/cloud_ft/final_adapter \
    adapters/cloud_ft_final

# Verify files
ls adapters/cloud_ft_final/
# Should show: adapter_config.json, adapter_model.safetensors
```

---

## 7. Convert for mlx-lm

The HuggingFace adapter needs a minor conversion for mlx-lm. The easiest approach:

```bash
# Install mlx-lm on your MacBook if not present
pip install mlx-lm

# Convert the adapter weights to mlx format
# mlx-lm can load safetensors adapters directly — no explicit conversion needed
# Just point --adapter-path at the downloaded directory:
uv run scripts/eval.py \
    --model mlx://mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
    --adapter-path adapters/cloud_ft_final \
    --testset data/testset.jsonl \
    --limit 50 \
    --out-dir data/runs
```

> **Note:** mlx-lm loads `.safetensors` LoRA adapters natively as long as `adapter_config.json`
> uses the standard PEFT format. If you see load errors, ensure the adapter was saved with
> `model.save_pretrained()` from PEFT (which `train_cloud.py` does by default).

---

## 8. Full Eval

Once adapter loads successfully:

```bash
uv run scripts/eval.py \
    --model mlx://mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
    --adapter-path adapters/cloud_ft_final \
    --testset data/testset.jsonl \
    --out-dir data/runs
```

Compare results to the local 600-iter run (`4d43a2.jsonl`, pass@1 = 0.710) to verify the
cloud-trained adapter matches.

---

## Tips and Gotchas

| Issue | Fix |
|-------|-----|
| OOM during training | Reduce `--batch-size` to 2 or add `--grad-accum 2` |
| Slow downloads for base model | Pre-cache the model: `python -c "from transformers import AutoModelForCausalLM; AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-Coder-7B-Instruct')"` |
| Flash Attention install fails | Skip it — training works without it, just ~20% slower |
| mlx-lm adapter load error | Ensure adapter was saved from `model.save_pretrained()`, not just `model.state_dict()` |
| Want to continue from a checkpoint | Add `--resume_from_checkpoint adapters/cloud_ft/checkpoint-N` to the TrainingArguments |

---

## Cost Estimate

| Provider | Instance | $/hr | 600-iter time | Est. cost |
|----------|----------|------|--------------|-----------|
| Lambda Labs | A100 80GB | ~$1.80 | 35 min | ~$1.05 |
| RunPod | H100 80GB | ~$2.50 | 25 min | ~$1.04 |
| Vast.ai | A100 (community) | ~$0.90 | 35 min | ~$0.53 |

Prices as of late 2026 — check current listings.
