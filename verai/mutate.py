"""
Regex-based Verilog bug injectors.

NOTE ON APPROACH: All operators work on source text, not an AST. pyverilog
can parse most of these files but its codegen normalises whitespace and
silently drops SystemVerilog constructs (always_comb, logic, etc.), making
roundtrip-through-AST unreliable for mutation testing. Text-based mutation
keeps the original structure intact and lets iverilog do the parse check.

Each operator is registered by name so it can be held out of training to test
generalization. Operators are deterministic given a seed.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from typing import Callable

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MutantSpec:
    operator: str
    location: str       # human-readable site
    original_text: str
    mutated_text: str


@dataclass
class Mutant:
    source: str
    spec: MutantSpec

    @property
    def fingerprint(self) -> str:
        return hashlib.md5(self.source.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Operator registry
# ---------------------------------------------------------------------------

_OPERATOR_REGISTRY: dict[str, Callable] = {}


def register(name: str):
    def decorator(fn):
        _OPERATOR_REGISTRY[name] = fn
        return fn
    return decorator


def all_operator_names() -> list[str]:
    return list(_OPERATOR_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Mutation operators
# ---------------------------------------------------------------------------

_CMP_FLIP = {
    ">": ">=", ">=": ">",
    "<": "<=", "<=": "<",
    "==": "!=", "!=": "==",
}


@register("flip_comparison")
def flip_comparison(src: str, rng: random.Random) -> list[Mutant]:
    """Change >, >=, <, <=, ==, != to a neighbouring operator."""
    mutants = []
    for op, replacement in _CMP_FLIP.items():
        pattern = r'(?<![=!<>])' + re.escape(op) + r'(?![=])'
        for m in re.finditer(pattern, src):
            start, end = m.start(), m.end()
            mutated = src[:start] + replacement + src[end:]
            mutants.append(Mutant(
                source=mutated,
                spec=MutantSpec(
                    operator="flip_comparison",
                    location=f"offset {start}",
                    original_text=op,
                    mutated_text=replacement,
                ),
            ))
    rng.shuffle(mutants)
    return mutants


@register("swap_blocking_nonblocking")
def swap_blocking_nonblocking(src: str, rng: random.Random) -> list[Mutant]:
    """Swap <= (non-blocking) ↔ = (blocking) inside always blocks."""
    mutants = []
    nb_pattern = re.compile(r'(\b\w[\w\[\]:, ]*?)\s*(<=)\s*')
    for m in nb_pattern.finditer(src):
        if m.group(2) == '<=':
            start = m.start(2)
            end = m.end(2)
            mutated = src[:start] + '=' + src[end:]
            mutants.append(Mutant(
                source=mutated,
                spec=MutantSpec(
                    operator="swap_blocking_nonblocking",
                    location=f"offset {start}",
                    original_text="<=",
                    mutated_text="=",
                ),
            ))
    rng.shuffle(mutants)
    return mutants


@register("remove_reset")
def remove_reset(src: str, rng: random.Random) -> list[Mutant]:
    """
    Replace a reset condition with 1'b0, disabling the reset branch entirely.

    Handles: if (rst), if (areset), if (!rst_n), if (reset || other_cond).
    Works for both single-statement and begin/end form because we only replace
    the condition — not the body.
    """
    mutants = []
    # Match if(...) where the condition contains a reset-like signal anywhere.
    # Paren matching: handle one level of nesting (posedge clk, posedge areset)
    # and simple compound conditions (reset || q==10).
    pat = re.compile(
        r'if\s*\(([^)]*\b(?:areset|reset|rst(?:_n|b)?)\b[^)]*)\)',
        re.IGNORECASE,
    )
    for m in pat.finditer(src):
        orig_cond = m.group(1)
        mutated = src[:m.start(1)] + "1'b0" + src[m.end(1):]
        mutants.append(Mutant(
            source=mutated,
            spec=MutantSpec(
                operator="remove_reset",
                location=f"offset {m.start()}",
                original_text=orig_cond.strip(),
                mutated_text="1'b0",
            ),
        ))
    rng.shuffle(mutants)
    return mutants


@register("off_by_one_constant")
def off_by_one_constant(src: str, rng: random.Random) -> list[Mutant]:
    """Increment or decrement integer literals by 1."""
    mutants = []
    pattern = re.compile(r"(?<!['\w])(\d+)(?!'[bodh])(?!\w)")
    for m in pattern.finditer(src):
        val = int(m.group(1))
        for delta in (+1, -1):
            new_val = val + delta
            if new_val < 0:
                continue
            mutated = src[:m.start()] + str(new_val) + src[m.end():]
            mutants.append(Mutant(
                source=mutated,
                spec=MutantSpec(
                    operator="off_by_one_constant",
                    location=f"offset {m.start()}",
                    original_text=str(val),
                    mutated_text=str(new_val),
                ),
            ))
    rng.shuffle(mutants)
    return mutants


@register("invert_enable")
def invert_enable(src: str, rng: random.Random) -> list[Mutant]:
    """Flip enable signals: en -> ~en, ~en -> en."""
    mutants = []
    en_pattern = re.compile(r'\b(en|enable|ce|load|we|wr_en|rd_en)\b', re.IGNORECASE)
    for m in en_pattern.finditer(src):
        start = m.start()
        if start > 0 and src[start - 1] == '~':
            mutated = src[:start - 1] + src[start:]
            orig = '~' + m.group(0)
            new = m.group(0)
        else:
            mutated = src[:start] + '~' + m.group(0) + src[m.end():]
            orig = m.group(0)
            new = '~' + m.group(0)
        mutants.append(Mutant(
            source=mutated,
            spec=MutantSpec(
                operator="invert_enable",
                location=f"offset {start}",
                original_text=orig,
                mutated_text=new,
            ),
        ))
    rng.shuffle(mutants)
    return mutants


@register("wrong_fsm_next_state")
def wrong_fsm_next_state(src: str, rng: random.Random) -> list[Mutant]:
    """
    In case-based FSM logic, replace a state transition with a different state.

    Finds state names from parameter/localparam definitions (any case, any
    length including single-char like A, B). Finds assignments where any of
    those state names appear on the RHS.
    """
    mutants = []

    # Collect state names from parameter and localparam definitions.
    # Handles: parameter A=0,B=1; / localparam S0=2'd0, S1=2'd1;
    # Accepts any identifier (not just UPPER_CASE).
    param_line_pat = re.compile(
        r'\b(?:parameter|localparam)\b(.*?)(?:;)', re.MULTILINE | re.DOTALL
    )
    state_name_pat = re.compile(
        r'\b([A-Za-z_]\w*)\s*=\s*(?:\d+\'[bodh])?\d+'
    )
    states: list[str] = []
    for m in param_line_pat.finditer(src):
        for nm in state_name_pat.finditer(m.group(1)):
            name = nm.group(1)
            # Skip generic parameter names that are clearly not states
            if name.upper() not in ('WIDTH', 'DEPTH', 'SIZE', 'N', 'M', 'W',
                                    'DATA_WIDTH', 'ADDR_WIDTH'):
                states.append(name)
    states = list(dict.fromkeys(states))  # deduplicate, preserve order

    if len(states) < 2:
        return mutants

    # Match: any_var <= STATE; or any_var = STATE;
    # This catches: state <= A; next = B1; next_state <= IDLE;
    state_assign_pat = re.compile(
        r'(\w+)\s*(<=?)\s*(' + '|'.join(re.escape(s) for s in states) + r')\s*;'
    )
    for m in state_assign_pat.finditer(src):
        current_state = m.group(3)
        alternatives = [s for s in states if s != current_state]
        if not alternatives:
            continue
        replacement = rng.choice(alternatives)
        mutated = src[:m.start(3)] + replacement + src[m.end(3):]
        mutants.append(Mutant(
            source=mutated,
            spec=MutantSpec(
                operator="wrong_fsm_next_state",
                location=f"offset {m.start()}",
                original_text=current_state,
                mutated_text=replacement,
            ),
        ))
    rng.shuffle(mutants)
    return mutants


@register("truncate_bit_width")
def truncate_bit_width(src: str, rng: random.Random) -> list[Mutant]:
    """
    Reduce bit widths by 1.

    Handles both literal widths ([7:0] → [6:0]) and parameterized widths
    ([WIDTH-1:0] → [WIDTH-2:0], [WIDTH:0] → [WIDTH-1:0]).
    """
    mutants = []
    # Upper bound: literal int OR identifier optionally followed by +/-int
    width_pat = re.compile(
        r'\[([A-Za-z_]\w*(?:\s*[-+]\s*\d+)?|\d+)\s*:\s*(\d+)\]'
    )
    for m in width_pat.finditer(src):
        hi_expr = m.group(1).strip()
        lo = int(m.group(2))

        if hi_expr.isdigit():
            hi = int(hi_expr)
            if hi <= lo or hi == 0:
                continue
            new_hi = str(hi - 1)
        else:
            # Parameterized: parse optional ±offset
            pm = re.match(r'^([A-Za-z_]\w*)\s*([-+])\s*(\d+)$', hi_expr)
            if pm:
                param, op, k = pm.group(1), pm.group(2), int(pm.group(3))
                if op == '-':
                    new_hi = f'{param}-{k + 1}'  # WIDTH-1 → WIDTH-2
                else:
                    new_k = k - 1
                    if new_k < 0:
                        continue
                    new_hi = param if new_k == 0 else f'{param}+{new_k}'
            else:
                # Bare param: WIDTH → WIDTH-1
                new_hi = f'{hi_expr}-1'

        mutated = src[:m.start(1)] + new_hi + src[m.end(1):]
        mutants.append(Mutant(
            source=mutated,
            spec=MutantSpec(
                operator="truncate_bit_width",
                location=f"offset {m.start()}",
                original_text=m.group(0),
                mutated_text=f'[{new_hi}:{lo}]',
            ),
        ))
    rng.shuffle(mutants)
    return mutants


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

DEFAULT_OPERATORS = all_operator_names()


def generate_mutants(
    source: str,
    operators: list[str] | None = None,
    seed: int = 42,
    max_per_operator: int = 5,
) -> list[Mutant]:
    """
    Apply each operator to source and return mutants.

    operators:  subset to apply; defaults to all registered.
    seed:       RNG seed for deterministic output.
    max_per_operator: cap per operator per call (global cap across problems is
                      handled in build_testset.py).
    """
    if operators is None:
        operators = DEFAULT_OPERATORS

    rng = random.Random(seed)
    seen_fingerprints: set[str] = set()
    result: list[Mutant] = []

    for op_name in operators:
        fn = _OPERATOR_REGISTRY.get(op_name)
        if fn is None:
            raise ValueError(f"Unknown mutation operator: {op_name!r}")
        candidates = fn(source, rng)
        kept = 0
        for mutant in candidates:
            if kept >= max_per_operator:
                break
            fp = mutant.fingerprint
            if fp in seen_fingerprints:
                continue
            seen_fingerprints.add(fp)
            result.append(mutant)
            kept += 1

    return result
