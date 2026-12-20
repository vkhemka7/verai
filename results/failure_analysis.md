# FT 7B (600-iter) Failure Analysis

**Model:** Qwen2.5-Coder-7B-Instruct-4bit + LoRA (600 iters)  
**Run:** `20261220T092122Z_...4d43a2.jsonl`  
**Total failures:** 108 / 372 (29.0%)  
**Sample:** 30 randomly selected failures (stratified by category, held-out ops included)

---

## Full-Population Category Counts

| Failure category | Count | % of failures | Holdout ops |
|-----------------|-------|--------------|-------------|
| identical (copy-paste) | 56 | 51.9% | 44 (78.6%) |
| sim_fail: bug not touched | 45 | 41.7% | 31 (68.9%) |
| sim_fail: reverted but other error | 3 | 2.8% | 0 |
| sim_fail: partial / wrong fix | 2 | 1.9% | 0 |
| compile_fail | 2 | 1.9% | 0 |

**Held-out operators** (`flip_comparison`, `wrong_fsm_next_state`) account for **75 of 108 failures (69.4%)**, despite being only 28% of the testset (106/372 examples).

---

## 30-Example Sample Counts

| Failure category | Sample count |
|-----------------|-------------|
| identical (copy-paste) | 15 |
| sim_fail: bug not touched | 10 |
| compile_fail | 2 |
| sim_fail: reverted but other error | 2 |
| sim_fail: partial/wrong fix | 1 |

---

## Failure Category Explanations

### 1. Identical / Copy-paste (56 total, 15 in sample)

The model returns the input module verbatim — no changes at all. Almost always triggered by held-out operators the model has never seen during training. The model recognizes the code is "buggy" but cannot identify the specific pattern that was mutated.

**Characteristic example (flip_comparison, holdout):**

> **Problem:** `Prob151_review2015_fsm` — operator: `flip_comparison`  
> **Bug:** `!=` was substituted for `==` somewhere in the FSM logic  
> **Model output:** returned the buggy module unchanged (zero-diff)  
>
> ```diff
> --- buggy
> +++ model
>   (no changes)
> ```
>
> **Why:** `flip_comparison` was not in training data. The model has no learned association between this operator's signature and the fix pattern. It sees a valid-looking Verilog module and finds no obvious issue.

---

### 2. sim_fail: Bug not touched (45 total, 10 in sample)

The model *does* change something in the code, but changes the wrong line/expression. The actual mutated line is left as-is. This suggests the model is guessing at the bug location rather than identifying the specific mutation.

**Characteristic example (flip_comparison, holdout):**

> **Problem:** `Prob139_2013_q2bfsm` — operator: `flip_comparison`  
> **Bug:** `!=` substituted for `==` in a comparison (mutated: `!=`, should be: `==`)  
> **Model change:** Rewrote an FSM state expression (`P1` → `P0`) — a structurally plausible but incorrect edit.
>
> ```diff
> --- buggy
> +++ model
>    assign f = (state != B);
> -  assign g = (state == G1) || (state == G2) || (state == P1);
> +  assign g = (state == G1) || (state == G2) || (state == P0);
> ```
>
> **Why:** The model spots that `state == G1 || G2 || P1/P0` looks like an FSM reachability bug and "fixes" it. The actual bug (`!=` where `==` is needed elsewhere) goes untouched.

---

### 3. compile_fail (2 total, 2 in sample)

The model changes code but introduces a syntax or type error. Both compile failures are on training operators, so the model at least attempted a fix — it just landed on an incorrect expression.

**Characteristic example (truncate_bit_width, training operator):**

> **Problem:** `Prob094_gatesv` — operator: `truncate_bit_width`  
> **Bug:** `[3:1]` was truncated to `[2:1]` in an index expression  
> **Model change:** Changed `out_any[2:1]` → `out_any[2:0]` — adjusted the LHS width instead of the RHS slice.
>
> ```diff
> --- buggy
> +++ model
>    assign out_both[2:0] = in[2:0] & in[3:1];
> -  assign out_any[2:1]  = in[2:0] | in[3:1];
> +  assign out_any[2:0]  = in[2:0] | in[3:1];
>    assign out_different = in^{in[0], in[3:1]};
> ```
>
> **Why:** The model correctly identifies the width mismatch but misidentifies which side needs fixing. Fixing `out_any[2:0]` leaves a width mismatch with the `out_any` port, causing a compile error.

---

### 4. sim_fail: Reverted but other error (3 total, 2 in sample)

The rarest category: the model correctly reverts the specific mutation (restores the original token), but *also* makes another change that breaks simulation. All 3 cases are on training operators.

---

### 5. sim_fail: Partial/wrong fix (2 total, 1 in sample)

The model attempts a plausible change near the bug location but doesn't fully restore correctness. Distinct from "bug not touched" in that the right line is at least identified.

---

## Key Takeaways

1. **Held-out operator regression is the dominant failure mode.** 75% of failures come from `flip_comparison` and `wrong_fsm_next_state` — operators excluded from training. Fine-tuning hurt base performance on these (base 7B: `flip_comparison` 38.8%, FT 7B: 31.2%).

2. **Copy-paste is the safe fallback for unseen patterns.** When the model cannot identify the bug type, returning the input unchanged (identical) is the most common outcome. This happens because the prompt asks for the "corrected module," and returning the input is a coherent but unhelpful response.

3. **Wrong-area edits outnumber correct attempts.** Even when the model changes something, it typically edits a structurally plausible-looking line rather than the actual mutation site. The model lacks operator-level pattern matching for unseen mutation types.

4. **Training-operator failures are mostly fixable bugs.** Only 33 of 108 failures are on training operators. Those mostly fall into sim_fail categories — the model almost always attempts a change, it just picks wrong. These are candidates for feedback-loop improvement (see Step 2 results).
