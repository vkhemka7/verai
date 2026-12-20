#!/bin/bash
# Launch 7B LoRA fine-tune overnight.
# Run from project root: bash adapters/qwen7b-v1/launch.sh
set -e
cd "$(dirname "$0")/../.."

LOG=adapters/qwen7b-v1/train.log

echo "Starting Qwen2.5-Coder-7B-Instruct-4bit LoRA fine-tune at $(date)" | tee "$LOG"
echo "Config: adapters/qwen7b-v1/config.yaml" | tee -a "$LOG"
echo "PID will be in adapters/qwen7b-v1/train.pid" | tee -a "$LOG"
echo "" | tee -a "$LOG"

caffeinate -d -i \
  uv run mlx_lm.lora --config adapters/qwen7b-v1/config.yaml --train \
  >> "$LOG" 2>&1 &

echo $! > adapters/qwen7b-v1/train.pid
echo "Launched with PID $(cat adapters/qwen7b-v1/train.pid)"
echo "Tail log: tail -f adapters/qwen7b-v1/train.log"
