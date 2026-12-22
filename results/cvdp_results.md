# CVDP Benchmark Results

**Benchmark**: NVIDIA CVDP — Non-Agentic Code Generation (Debugging), category cid016  
**Problems**: 35 multi-bug SystemVerilog RTL modules  
**Date**: 2026-12-21  
**Harness**: Native cocotb 2.1.0 + Icarus Verilog 13.0 (no Docker)

---

## Summary Table

| Model | Pass Rate | Passes / 35 |
|-------|-----------|-------------|
| FT 1.5B (qwen1.5b-v1) | 0.0% | 0 |
| FT 7B 600 steps (qwen7b-v1-resumed2) | 2.9% | 1 |
| Base 7B (Qwen2.5-Coder-7B-Instruct-4bit) | 5.7% | 2 |
| **Opus 4.8** | **65.7%** | **23** |

Fine-tuning on the VerAI dataset did not help on CVDP — base 7B outperforms FT 7B 600.

---

## Fairness Checks

### Golden Solutions
CVDP's golden reference solutions are withheld from the public HuggingFace dataset ("excluded to mitigate data contamination", per the benchmark README). Confirmed: no `with_solutions` configuration exists in the HF dataset at all — only `cvdp_nonagentic_code_generation_no_commercial` and commercial/agentic variants are available. The only locally available example with a solution is lfsr_8bit (cid003, non-cid016), which passes 3/3 tests with the native harness. No cid016 golden solutions can be run, so no problem-level exclusions are possible. All 35 buggy inputs correctly fail the native harness (sanity check: 35/35).

### Input Truncation
None. The 35 prompts range from ~300 to 7,367 tokens. All fit well within the 32,768-token Qwen2.5-Coder context window (even with 4,096 output tokens reserved: threshold is 28,672 tokens; zero prompts exceed this).

### Output Truncation
`max_tokens=4096` was used for all models including Opus. The largest RTL output file in the dataset is 3,071 tokens (axi_alu), so 4,096 is sufficient. Spot-check of FT 1.5B on galois_encryption (the longest-generating problem, 1,010s) confirmed 2,394 tokens of complete output with `endmodule` present. Across all three local models, **0 of 102 failures** showed compile errors — every failure was a simulation failure (cocotb tests ran, logic was wrong). No reruns needed.

### Code Extraction Audit
Post-hoc audit confirmed the code extractor (`extract_code_blocks`) worked correctly throughout. The extractor handles all response formats: `\`\`\`systemverilog`, `\`\`\`verilog`, `\`\`\`sv`, bare `\`\`\`` fences, and bare `module...endmodule` fallback. 15 fast problems were re-run across all 3 local models to verify extraction quality: **15/15 produced complete modules** with the correct module name and `endmodule` terminator (23–60 lines of RTL). The 1 `no_code` case (FT 1.5B / montgomery_0001) was correctly detected and excluded. All other failures are logic errors, not extraction failures.

### Failure Categorization (Local Models)

| Category | FT 1.5B | Base 7B | FT 7B 600 |
|----------|---------|---------|-----------|
| Wrong logic (simulation fails) | 30 | 30 | 32 |
| Runaway simulation (test > 60s) | 3 | 1 | 1 |
| No code block extracted | 1 | 0 | 0 |
| Compile error | 0 | 0 | 0 |
| **Total failures** | **35** | **33** | **34** |

The dominant failure mode is wrong logic — the generated code is syntactically valid SystemVerilog that compiles but does not pass the testbench. Local models are not generating incomplete or truncated modules.

---

## Per-Problem Results

| # | Problem | FT 1.5B | Base 7B | FT 7B 600 | Opus 4.8 |
|---|---------|:-------:|:-------:|:---------:|:--------:|
| 1 | 32_bit_Brent_Kung_PP_adder | ✗ | ✗ | ✗ | ✓ |
| 2 | 64b66b_encoder | ✗ | ✗ | ✗ | ✓ |
| 3 | Carry_Lookahead_Adder | ✗ | ✗ | ✗ | ✗ |
| 4 | String_to_ASCII | ✗ | ✗ | ✗ | ✓ |
| 5 | apb_dsp_op | ✗ | ✗ | ✗ | ✗ |
| 6 | arithmetic_progression_generator | ✗ | ✗ | ✗ | ✓ |
| 7 | axi_alu | ✗ | ✗ | ✗ | ✗ |
| 8 | cache_lru | ✗ | ✓ | ✗ | ✓ |
| 9 | caesar_cipher | ✗ | ✗ | ✗ | ✗ |
| 10 | cdc_pulse_synchronizer | ✗ | ✗ | ✗ | ✓ |
| 11 | coffee_machine | ✗ | ✗ | ✗ | ✗ |
| 12 | data_serializer | ✗ | ✗ | ✗ | ✓ |
| 13 | filo | ✗ | ✗ | ✗ | ✓ |
| 14 | fsm_seq_detector | ✗ | ✗ | ✗ | ✓ |
| 15 | galois_encryption | ✗ | ✗ | ✗ | ✗ |
| 16 | generic_nbit_counter | ✗ | ✗ | ✗ | ✓ |
| 17 | grayscale_image | ✗ | ✓ | ✗ | ✓ |
| 18 | image_stego | ✗ | ✗ | ✗ | ✓ |
| 19 | kogge_stone_adder | ✗ | ✗ | ✗ | ✓ |
| 20 | line_buffer | ✗ | ✗ | ✗ | ✗ |
| 21 | manchester_enc | ✗ | ✗ | ✗ | ✓ |
| 22 | modified_booth_mul_0002 | ✗ | ✗ | ✗ | ✓ |
| 23 | modified_booth_mul_0005 | ✗ | ✗ | ✗ | ✗ |
| 24 | montgomery_0001 | ✗ | ✗ | ✗ | ✓ |
| 25 | montgomery_0002 | ✗ | ✗ | ✗ | ✓ |
| 26 | morse_code | ✗ | ✗ | ✗ | ✓ |
| 27 | mux_synch | ✗ | ✗ | ✗ | ✓ |
| 28 | prim_max | ✗ | ✗ | ✗ | ✓ |
| 29 | radix2_div | ✗ | ✗ | ✗ | ✓ |
| 30 | rgb2ycbcr | ✗ | ✗ | ✗ | ✓ |
| 31 | scrambler_0001 | ✗ | ✗ | ✗ | ✗ |
| 32 | scrambler_0009 | ✗ | ✗ | ✗ | ✗ |
| 33 | signal_correlator | ✗ | ✗ | ✗ | ✓ |
| 34 | sobel_filter | ✗ | ✗ | ✓ | ✗ |
| 35 | swizzler | ✗ | ✗ | ✗ | ✗ |

Note: FT 7B solves sobel_filter, which Opus 4.8 fails. Opus 4.8 fails 12 problems in total.

---

## Interpretation

**CVDP is much harder than VerAI.** Local models that reached 61.8% on VerAI score near-zero here (0–5.7%). The key differences:

- **Bug complexity**: CVDP problems contain multiple interacting bugs in production-grade RTL (AXI buses, Montgomery multipliers, image pipelines). VerAI uses single-site mutation-introduced bugs in simpler modules.
- **Module size**: CVDP RTL files range from 100–3,000+ tokens. VerAI problems are smaller.
- **Domain shift**: Fine-tuning on VerAI data did not generalize to CVDP. FT 7B (2.9%) slightly underperforms base 7B (5.7%), suggesting the fine-tuning adapted the model to VerAI-style simple fixes and hurt its broader debugging ability.

**35 problems is a small sample.** Each problem is worth 2.9 percentage points, so a difference of 1 problem (e.g., FT 7B vs base 7B) is within noise. The local-model scores (0–5.7%) are all effectively near-zero; the gap between them is not statistically meaningful.

**Opus 4.8 is strong but not perfect.** It fails 12/35 problems, including the two largest modules (axi_alu at 3,071 tokens and galois_encryption at 2,375 tokens), and both scrambler variants. The hardest problems (axi_alu, galois_encryption, apb_dsp_op, coffee_machine) are beyond all models tested.

---

## Comparison with VerAI Results

| Model | VerAI (155 problems) | CVDP (35 problems) |
|-------|---------------------|---------------------|
| FT 1.5B (best checkpoint) | 61.8% | 0.0% |
| Base 7B | ~5% (est.) | 5.7% |
| FT 7B 600 | — | 2.9% |
| Opus 4.8 | — | 65.7% |

VerAI fine-tuning produces dramatic gains on the VerAI eval set but zero benefit on out-of-distribution CVDP problems — the classic overfitting-to-benchmark pattern. This is expected given VerAI's training data is mutation-based bugs from the same distribution as the eval.
