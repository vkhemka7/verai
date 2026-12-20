# Resume Commands

## Current run: qwen7b-v1-resumed2 (overall iters 250 → 600)

Training running as PID 66873, saving to `adapters/qwen7b-v1-resumed2/`.
Resumed from `adapters/qwen7b-v1-resumed/0000050_adapters.safetensors` (overall iter 250).
val_batches=10, steps_per_eval=100 (fast validation).
Checkpoints saved every 50 resumed2-iters.

### To resume from the latest checkpoint in qwen7b-v1-resumed2

Find the latest checkpoint:
```bash
ls -t adapters/qwen7b-v1-resumed2/*_adapters.safetensors | head -1
```

Resumed2-iter → overall iter mapping (base = 250):

| Checkpoint file | Resumed2 iter | Overall iter |
|----------------|--------------|-------------|
| 0000050_adapters.safetensors | 50 | 300 |
| 0000100_adapters.safetensors | 100 | 350 |
| 0000150_adapters.safetensors | 150 | 400 |
| 0000200_adapters.safetensors | 200 | 450 |
| 0000250_adapters.safetensors | 250 | 500 |
| 0000300_adapters.safetensors | 300 | 550 |
| 0000350_adapters.safetensors | 350 | 600 (final) |

Resume command (adjust REMAINING = 600 − overall_iter):
```bash
mkdir -p adapters/qwen7b-v1-resumed3
nohup caffeinate -d -i uv run mlx_lm.lora \
  --config adapters/qwen7b-v1-resumed2/config.yaml \
  --train \
  --iters <REMAINING> \
  --adapter-path adapters/qwen7b-v1-resumed3 \
  --resume-adapter-file adapters/qwen7b-v1-resumed2/<CHECKPOINT_FILE> \
  >> adapters/qwen7b-v1-resumed3/train.log 2>&1 &
echo $! > adapters/qwen7b-v1-resumed3/train.pid
```

## Previous runs

### qwen7b-v1-resumed (overall iters 200 → 250, then stopped)
- Checkpoint saved: `adapters/qwen7b-v1-resumed/0000050_adapters.safetensors` (overall iter 250)
- Stopped because: full val_batches=-1 made each validation ~49 min (too slow)

### qwen7b-v1 (overall iters 0 → 200, then stopped)
- Checkpoint: `adapters/qwen7b-v1/0000200_adapters.safetensors` (overall iter 200)
- Eval result: 59.9% micro, 43.4% macro (identical spike to 35%)
