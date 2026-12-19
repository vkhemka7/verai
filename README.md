# VerAI

Fine-tune a small local LLM to find and fix bugs in Verilog RTL.

## Goal

Build an eval harness, establish a baseline, then train on mutation-based data to push pass@1 on the VerilogEval benchmark. The pipeline is designed so the same sim/eval core can be reused for training data generation, a feedback-retry agent loop, and RL.

## Stack

- **Hardware**: M4 MacBook Pro 16GB
- **Simulator**: Icarus Verilog (`iverilog`/`vvp`)
- **Local inference**: `mlx-lm`
- **API inference**: Anthropic (claude-*) or OpenAI (gpt-*, o1-*, o3-*)
- **Package manager**: `uv`

## Quick start

```bash
# Install dependencies
uv sync

# Smoke test (sim pipeline only, no API key needed)
uv run scripts/smoke_test.py

# Or with Anthropic API
ANTHROPIC_API_KEY=... uv run scripts/smoke_test.py

# Download VerilogEval v2 and validate reference solutions
uv run scripts/fetch_verilogeval.py

# Build mutation test set
uv run scripts/build_testset.py

# Run eval with a frontier model
ANTHROPIC_API_KEY=... uv run scripts/eval.py --model claude-opus-4-8

# Run eval with a local model
uv run scripts/eval.py --model mlx://mlx-community/Qwen2.5-Coder-7B-Instruct-4bit

# Run tests
uv run pytest tests/ -v
```

## Project layout

```
verai/
├── verai/
│   ├── sim.py        # iverilog/vvp wrapper with hard timeout
│   ├── mutate.py     # parse-tree based bug injectors
│   └── model.py      # unified interface: mlx-lm + Anthropic + OpenAI
├── scripts/
│   ├── fetch_verilogeval.py  # download + validate VerilogEval v2
│   ├── build_testset.py      # apply mutators, keep compiles-but-fails
│   ├── eval.py               # run any model, write per-example JSONL
│   └── smoke_test.py         # end-to-end check: model writes mux, sim runs
├── tests/
│   ├── test_sim.py
│   └── test_mutate.py
└── data/
    ├── verilogeval/   # one dir per problem: spec.txt, reference.v, testbench.v
    ├── testset.jsonl  # mutation test set
    └── runs/          # per-eval run JSONL files
```

## Design decisions

### Simulation (`sim.py`)

`iverilog` compiles both the design and testbench into a single binary, `vvp` runs it. The hard timeout (`subprocess.run(timeout=...)`) kills mutants that loop forever — without it, one infinite-loop mutant would stall the whole pipeline. `SimResult` carries `compiled?`, `passed?`, `mismatch_count`, `timed_out?`, and raw stderr so downstream callers can filter on any dimension.

Pass/fail detection uses explicit `PASS` / `FAIL` / `MISMATCH` keywords from the testbench output, with return-code fallback. VerilogEval testbenches follow this convention.

### Mutation (`mutate.py`)

Operators work on the source text (not the pyverilog AST output) because pyverilog's codegen normalises whitespace and loses some constructs, making it hard to verify the mutant is syntactically valid. The operators are registered in a dict so they can be held out at training time to test generalization. Each mutant is identified by an MD5 fingerprint of its full source, deduplicating across operators.

**Operators:**
| Name | What it does |
|------|-------------|
| `flip_comparison` | `>` ↔ `>=`, `==` ↔ `!=`, etc. |
| `swap_blocking_nonblocking` | `<=` ↔ `=` in always blocks |
| `remove_reset` | Deletes the reset branch |
| `off_by_one_constant` | Increments/decrements integer literals |
| `invert_enable` | `en` → `~en` and vice versa |
| `wrong_fsm_next_state` | Swaps a next-state assignment to the wrong state |
| `truncate_bit_width` | Reduces `[N:0]` to `[N-1:0]` |

The operator list is intentionally extensible — add a function decorated with `@register("name")` and it's automatically included.

### Model interface (`model.py`)

Three backends behind one `.fix(spec, buggy_code)` call: local `mlx-lm`, Anthropic API, OpenAI API. The prompt template is versioned (`PROMPT_VERSION`) so eval runs are reproducible even after prompt changes. Greedy decoding (`temperature=0`) by default for deterministic baselines; tunable for diversity experiments. The model logs a warning when input is truncated — truncation is a correctness hazard for Verilog since the full module context matters.

### Test set construction (`build_testset.py`)

Keeps only mutants that **compile but fail** — the useful signal for a repair model. Mutants that don't compile are noise (the model can't produce a syntactically valid fix without understanding the error); mutants that pass are trivially equivalent. Per-problem cap prevents large designs from dominating the distribution.

### Eval (`eval.py`)

Each run writes a JSONL file keyed by a timestamped run ID. The first line is a metadata record. This makes it easy to compare runs and replay analysis without re-running inference. `pass@1` is the primary metric (single greedy sample). Later, increase samples for `pass@k`.

## Extension points

| Future work | Where to hook in |
|-------------|-----------------|
| Training data generation | Add `scripts/build_training_data.py`; reuse `mutate.py` + `sim.py`; filter near-duplicates to VerilogEval/HDLBits |
| Feedback/retry agent loop | Wrap `eval.py`'s inner loop; pass `sim.stderr` back to the model for a second attempt |
| Real-bug benchmark | Add a `scripts/fetch_git_bugs.py` that extracts before/after pairs from git history |
| RL training | The `SimResult.passed` bool is already a reward signal; wire `eval.py` → `mlx-lm` trainer |
| Held-out operators | Pass `--operators` to `build_testset.py` to exclude operators from training; evaluate on the full set |
