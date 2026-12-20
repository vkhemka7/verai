#!/usr/bin/env python3
"""
Cloud LoRA fine-tuning for Qwen2.5-Coder-7B-Instruct on a single A100/H100.

Reproduces the VerAI training setup using HuggingFace PEFT/TRL:
  - LoRA rank 8, alpha 16, targeting q/k/v/o projections
  - bf16, gradient checkpointing
  - max_seq_length 4096
  - Small validation sample for fast iteration
  - Saves adapter checkpoints every 50 steps

Usage:
    python scripts/train_cloud.py \
        --train-file data/train.jsonl \
        --valid-file data/valid.jsonl \
        --output-dir adapters/cloud_ft \
        [--model-name Qwen/Qwen2.5-Coder-7B-Instruct] \
        [--iters 600] [--batch-size 4] [--lr 2e-5]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    TrainerCallback,
    TrainingArguments,
)
from trl import SFTTrainer


# ---------------------------------------------------------------------------
# Prompt template (must match verai/model.py PROMPT_VERSION = "v1")
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an expert RTL designer. When given a Verilog module specification and \
a buggy implementation, output the corrected full module — nothing else. \
Return only the Verilog code inside a fenced code block like:
```verilog
<corrected module here>
```
Do not explain; output only the code block."""

USER_TEMPLATE = """\
## Specification
{spec}

## Buggy Implementation
```verilog
{buggy_code}
```

Output the corrected Verilog module."""


def build_chat_text(ex: dict, tokenizer) -> str:
    """Format a training example as a full chat turn string."""
    spec = ex.get("spec", "")
    buggy = ex.get("buggy_code", "")
    reference = ex.get("reference_code", "")

    user_msg = USER_TEMPLATE.format(spec=spec, buggy_code=buggy)
    assistant_msg = f"```verilog\n{reference}\n```"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": assistant_msg},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def tokenize_and_mask(examples: dict, tokenizer, max_len: int) -> dict:
    """
    Tokenize and create labels with the prompt masked out.
    Only the assistant response contributes to the loss.
    """
    input_ids_list, labels_list, attn_list = [], [], []

    for text in examples["text"]:
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_len,
            padding=False,
            return_tensors=None,
        )
        ids = enc["input_ids"]
        attn = enc["attention_mask"]

        # Find where the assistant response starts (after the last user turn)
        # Apply the template with add_generation_prompt=True to find the cutoff
        prompt_text = text[: text.rfind("```verilog")]  # rough cutoff before answer
        prompt_enc = tokenizer(prompt_text, truncation=True, max_length=max_len)
        prompt_len = len(prompt_enc["input_ids"])

        labels = [-100] * prompt_len + ids[prompt_len:]
        labels = labels[:max_len]

        input_ids_list.append(ids)
        labels_list.append(labels)
        attn_list.append(attn)

    return {"input_ids": input_ids_list, "attention_mask": attn_list, "labels": labels_list}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--train-file", default="data/train.jsonl", type=Path)
    parser.add_argument("--valid-file", default="data/valid.jsonl", type=Path)
    parser.add_argument("--output-dir", default="adapters/cloud_ft", type=Path)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--iters", type=int, default=600,
                        help="Total optimizer steps (not epochs)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--valid-limit", type=int, default=100,
                        help="Max validation examples (small sample for fast eval)")
    parser.add_argument("--save-steps", type=int, default=50)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}  |  Model: {args.model_name}")

    # --- Load model and tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # --- LoRA config (matches mlx-lm qwen7b setup: rank 8, 16 layers) ---
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        bias="none",
        inference_mode=False,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # --- Build datasets ---
    train_rows = load_jsonl(args.train_file)
    valid_rows = load_jsonl(args.valid_file)[: args.valid_limit]

    def to_text(rows):
        return [{"text": build_chat_text(r, tokenizer)} for r in rows]

    train_ds = Dataset.from_list(to_text(train_rows))
    valid_ds = Dataset.from_list(to_text(valid_rows))

    # Compute number of epochs from desired optimizer steps
    steps_per_epoch = max(1, len(train_rows) // (args.batch_size * args.grad_accum))
    num_epochs = max(1, (args.iters + steps_per_epoch - 1) // steps_per_epoch)
    print(f"Train examples: {len(train_rows)}, valid: {len(valid_rows)}")
    print(f"Steps/epoch: {steps_per_epoch}, target iters: {args.iters}, epochs: {num_epochs}")

    # --- Training args ---
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.save_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=5,
        load_best_model_at_end=False,
        report_to="none",
        dataloader_num_workers=4,
        remove_unused_columns=False,
        optim="adamw_torch",
        max_steps=args.iters,
    )

    # --- Trainer ---
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        tokenizer=tokenizer,
        packing=False,
    )

    trainer.train()

    # Save final adapter
    final_adapter_path = args.output_dir / "final_adapter"
    model.save_pretrained(str(final_adapter_path))
    tokenizer.save_pretrained(str(final_adapter_path))
    print(f"\nFinal adapter saved to: {final_adapter_path}")
    print("To use locally with mlx-lm, convert with: mlx_lm.convert ...")
    print("Or load directly with: AutoPeftModelForCausalLM.from_pretrained(...)")


if __name__ == "__main__":
    main()
