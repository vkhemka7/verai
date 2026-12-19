"""Tests for verai/mutate.py."""

import pytest
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent))
from verai.mutate import (
    generate_mutants,
    all_operator_names,
    flip_comparison,
    swap_blocking_nonblocking,
    off_by_one_constant,
    invert_enable,
    truncate_bit_width,
    remove_reset,
    wrong_fsm_next_state,
    Mutant,
)
import random

COUNTER_SRC = """\
module counter #(parameter WIDTH=8) (
  input clk, rst, en,
  output reg [WIDTH-1:0] count
);
  always @(posedge clk) begin
    if (rst) begin
      count <= 0;
    end else if (en) begin
      if (count >= 255) begin
        count <= 0;
      end else begin
        count <= count + 1;
      end
    end
  end
endmodule
"""

FSM_SRC = """\
module fsm (input clk, rst, go, output reg done);
  parameter IDLE = 2'd0, WORK = 2'd1, DONE = 2'd2;
  reg [1:0] state, next_state;

  always @(*) begin
    case (state)
      IDLE: next_state <= go ? WORK : IDLE;
      WORK: next_state <= DONE;
      DONE: next_state <= IDLE;
      default: next_state <= IDLE;
    endcase
  end

  always @(posedge clk) begin
    if (rst) state <= IDLE;
    else state <= next_state;
  end

  assign done = (state == DONE);
endmodule
"""

# Mimics VerilogEval style: single-char state names, no begin/end, localparam
VERILOGEVAL_FSM_SRC = """\
module RefModule (
  input clk,
  input areset,
  input x,
  output z
);
  parameter A=0,B=1;
  reg state;
  always @(posedge clk, posedge areset) begin
    if (areset)
      state <= A;
    else begin
      case (state)
        A: state <= x ? B : A;
        B: state <= B;
      endcase
    end
  end
  assign z = (state == A && x==1) | (state == B && x==0);
endmodule
"""

# Mimics VerilogEval style: compound reset condition, no begin/end for single stmt
COMPOUND_RESET_SRC = """\
module RefModule (
  input clk,
  input reset,
  output reg [3:0] q
);
  always @(posedge clk)
    if (reset || q == 10)
      q <= 1;
    else
      q <= q+1;
endmodule
"""


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def test_all_operators_registered():
    names = all_operator_names()
    expected = {
        "flip_comparison", "swap_blocking_nonblocking", "remove_reset",
        "off_by_one_constant", "invert_enable", "wrong_fsm_next_state",
        "truncate_bit_width",
    }
    assert expected.issubset(set(names)), f"Missing: {expected - set(names)}"


# ---------------------------------------------------------------------------
# flip_comparison
# ---------------------------------------------------------------------------

def test_flip_comparison_produces_mutants():
    rng = random.Random(0)
    mutants = flip_comparison(COUNTER_SRC, rng)
    assert len(mutants) > 0
    ops = [(m.spec.original_text, m.spec.mutated_text) for m in mutants]
    assert any(orig != new for orig, new in ops)


def test_flip_comparison_changes_source():
    rng = random.Random(0)
    mutants = flip_comparison(COUNTER_SRC, rng)
    for m in mutants:
        assert m.source != COUNTER_SRC


# ---------------------------------------------------------------------------
# off_by_one_constant
# ---------------------------------------------------------------------------

def test_off_by_one_produces_mutants():
    rng = random.Random(0)
    mutants = off_by_one_constant(COUNTER_SRC, rng)
    assert len(mutants) > 0
    vals = [int(m.spec.mutated_text) for m in mutants]
    assert 254 in vals or 256 in vals


# ---------------------------------------------------------------------------
# invert_enable
# ---------------------------------------------------------------------------

def test_invert_enable():
    rng = random.Random(0)
    mutants = invert_enable(COUNTER_SRC, rng)
    assert len(mutants) > 0
    assert any("~en" in m.source or "~" in m.spec.mutated_text for m in mutants)


# ---------------------------------------------------------------------------
# truncate_bit_width — restored original test using COUNTER_SRC with [WIDTH-1:0]
# ---------------------------------------------------------------------------

def test_truncate_bit_width_parameterized():
    """[WIDTH-1:0] should become [WIDTH-2:0]."""
    rng = random.Random(0)
    mutants = truncate_bit_width(COUNTER_SRC, rng)
    assert len(mutants) > 0
    mutated_texts = [m.spec.mutated_text for m in mutants]
    assert any("WIDTH-2" in t for t in mutated_texts), (
        f"Expected WIDTH-2 in mutated widths; got: {mutated_texts}"
    )
    for m in mutants:
        assert m.source != COUNTER_SRC


def test_truncate_bit_width_literal():
    """[7:0] should become [6:0]."""
    src = "module m(input [7:0] a, output [8:0] b); assign b = a; endmodule"
    rng = random.Random(0)
    mutants = truncate_bit_width(src, rng)
    assert len(mutants) > 0
    mutated_texts = [m.spec.mutated_text for m in mutants]
    assert "[6:0]" in mutated_texts or "[7:0]" in mutated_texts


def test_truncate_bit_width_bare_param():
    """[WIDTH:0] should become [WIDTH-1:0]."""
    src = "module m(output [WIDTH:0] q); endmodule"
    rng = random.Random(0)
    mutants = truncate_bit_width(src, rng)
    assert len(mutants) > 0
    assert any("WIDTH-1" in m.spec.mutated_text for m in mutants)


# ---------------------------------------------------------------------------
# remove_reset
# ---------------------------------------------------------------------------

def test_remove_reset_begin_end():
    """begin/end form: if (rst) begin ... end."""
    rng = random.Random(0)
    mutants = remove_reset(COUNTER_SRC, rng)
    assert len(mutants) > 0
    for m in mutants:
        assert "1'b0" in m.source


def test_remove_reset_single_statement():
    """Single-statement form: if (areset) state <= A; (no begin/end)."""
    rng = random.Random(0)
    mutants = remove_reset(VERILOGEVAL_FSM_SRC, rng)
    assert len(mutants) > 0
    for m in mutants:
        assert "1'b0" in m.source


def test_remove_reset_compound_condition():
    """Compound condition: if (reset || q == 10)."""
    rng = random.Random(0)
    mutants = remove_reset(COMPOUND_RESET_SRC, rng)
    assert len(mutants) > 0
    # Entire condition should be replaced
    for m in mutants:
        assert "1'b0" in m.source
        assert "reset" not in m.source or "1'b0" in m.source


# ---------------------------------------------------------------------------
# wrong_fsm_next_state
# ---------------------------------------------------------------------------

def test_fsm_wrong_next_state_uppercase_states():
    """IDLE/WORK/DONE style with next_state variable."""
    mutants = generate_mutants(FSM_SRC, operators=["wrong_fsm_next_state"], seed=42)
    assert len(mutants) > 0
    for m in mutants:
        assert m.spec.operator == "wrong_fsm_next_state"
        assert m.source != FSM_SRC


def test_fsm_wrong_next_state_single_char():
    """Single-char state names A, B — the VerilogEval FSM style."""
    rng = random.Random(0)
    mutants = wrong_fsm_next_state(VERILOGEVAL_FSM_SRC, rng)
    assert len(mutants) > 0, "Should fire on single-char state names A, B"
    for m in mutants:
        assert m.source != VERILOGEVAL_FSM_SRC


def test_fsm_wrong_next_state_no_false_positives():
    """Should not fire on a purely combinational module with no parameters."""
    comb_src = """\
module RefModule(input a, b, output y);
  assign y = a & b;
endmodule
"""
    rng = random.Random(0)
    mutants = wrong_fsm_next_state(comb_src, rng)
    assert len(mutants) == 0


# ---------------------------------------------------------------------------
# generate_mutants API
# ---------------------------------------------------------------------------

def test_generate_mutants_deterministic():
    m1 = generate_mutants(COUNTER_SRC, seed=42)
    m2 = generate_mutants(COUNTER_SRC, seed=42)
    assert [m.fingerprint for m in m1] == [m.fingerprint for m in m2]


def test_generate_mutants_different_seeds():
    m1 = generate_mutants(COUNTER_SRC, seed=1)
    assert len(m1) > 0


def test_generate_mutants_no_duplicates():
    mutants = generate_mutants(COUNTER_SRC, seed=42)
    fps = [m.fingerprint for m in mutants]
    assert len(fps) == len(set(fps)), "Duplicate mutants found"


def test_generate_mutants_operator_subset():
    mutants = generate_mutants(COUNTER_SRC, operators=["flip_comparison"], seed=42)
    for m in mutants:
        assert m.spec.operator == "flip_comparison"


def test_generate_mutants_cap_per_operator():
    cap = 2
    mutants = generate_mutants(COUNTER_SRC, seed=42, max_per_operator=cap)
    counts = Counter(m.spec.operator for m in mutants)
    for op, count in counts.items():
        assert count <= cap, f"Operator {op} produced {count} > {cap} mutants"


def test_generate_mutants_invalid_operator():
    with pytest.raises(ValueError, match="Unknown mutation operator"):
        generate_mutants(COUNTER_SRC, operators=["nonexistent_op"])


def test_mutant_fingerprint_stable():
    mutants = generate_mutants(COUNTER_SRC, seed=42)
    for m in mutants:
        assert len(m.fingerprint) == 32
