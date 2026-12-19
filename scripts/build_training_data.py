#!/usr/bin/env python3
"""
Build fine-tuning training data for Verilog bug-fixing.

Data source: ESCAD/OpenRTLSet (131k Verilog modules with NL descriptions).

Pipeline stages (yield printed at each):
  1. download        – raw examples from ESCAD/OpenRTLSet
  2. fast-filter     – not-testbench, not-synthetic, single-module, token-budget
  3. pre-sample      – cap before expensive compilation check (configurable)
  4. compile-check   – iverilog -g2012 (parallelized)
  5. dedup           – MinHash/LSH within-corpus near-dup removal (Jaccard > 0.8)
  6. leakage         – drop near-dupes of VerilogEval refs (Jaccard > 0.5)
                       + HDLBits name/comment matches
  7. mutants         – apply operators excluding holdout, cap per module
  8. diff-check      – behavioral diff with auto-generated random-stimulus tb (parallelized)
  9. final           – 95/5 train/valid split, mlx-lm chat format

Usage:
    uv run scripts/build_training_data.py
    uv run scripts/build_training_data.py --holdout flip_comparison,wrong_fsm_next_state
    uv run scripts/build_training_data.py --pre-sample 20000 --workers 12
    uv run scripts/build_training_data.py --target-pairs 7500

Output: data/train.jsonl, data/valid.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import random
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from tqdm import tqdm
from datasketch import MinHash, MinHashLSH

sys.path.insert(0, str(Path(__file__).parent.parent))
from verai.mutate import generate_mutants, all_operator_names
from verai.model import SYSTEM_PROMPT, USER_TEMPLATE
from verai.sim import simulate, DEFAULT_TIMEOUT

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DATASET_ID = "ESCAD/OpenRTLSet"
HOLDOUT_DEFAULT = "flip_comparison,wrong_fsm_next_state"
DEDUP_THRESHOLD = 0.80          # within-corpus Jaccard threshold
LEAKAGE_THRESHOLD = 0.50        # vs VerilogEval reference solutions
NUM_PERM = 128                  # MinHash permutations
SHINGLE_K = 5                   # character n-gram size

# Token budget: system + user template = ~300 chars overhead at ~3.5 chars/token
# Target prompt < 2048 tokens → content budget
MAX_CONTENT_CHARS = 6500        # len(spec) + len(code) upper bound

MAX_MUTANTS_PER_OP_PER_MODULE = 3
MAX_MUTANTS_PER_MODULE = 8
DIFF_N_CYCLES = 200             # clock cycles (or combinational steps)
DIFF_TIMEOUT = 5                # seconds per differential simulation
VALID_FRAC = 0.05
PRE_SAMPLE_DEFAULT = 25_000     # sample before compilation check; increase if target_pairs not reached
TARGET_PAIRS_DEFAULT = 7_500


# ---------------------------------------------------------------------------
# Helpers: normalization and MinHash
# ---------------------------------------------------------------------------

def normalize_verilog(src: str) -> str:
    src = re.sub(r'//[^\n]*', '', src)
    src = re.sub(r'/\*.*?\*/', '', src, flags=re.DOTALL)
    return re.sub(r'\s+', ' ', src.lower()).strip()


def make_minhash(text: str) -> MinHash:
    m = MinHash(num_perm=NUM_PERM)
    norm = normalize_verilog(text)
    for i in range(len(norm) - SHINGLE_K + 1):
        m.update(norm[i:i + SHINGLE_K].encode())
    return m


# ---------------------------------------------------------------------------
# Helpers: fast corpus filters
# ---------------------------------------------------------------------------

_TB_NAME_RE = re.compile(
    r'^(tb_|test_|tb$)|(_tb|_test|_testbench|_bench)$', re.IGNORECASE
)
_TB_SYSTASK_RE = re.compile(r'\$monitor\b|\$dumpfile\b', re.IGNORECASE)
_SYNTHETIC_RE = re.compile(r'\bparam\d+\b|\bwire\d+\b|\breg\d+\b')
_MODULE_RE = re.compile(r'\bmodule\b', re.IGNORECASE)
_ENDMODULE_RE = re.compile(r'\bendmodule\b', re.IGNORECASE)


def is_testbench(code: str) -> bool:
    name_m = re.search(r'\bmodule\s+(\w+)', code)
    if name_m and _TB_NAME_RE.search(name_m.group(1)):
        return True
    return bool(_TB_SYSTASK_RE.search(code))


def is_synthetic(code: str) -> bool:
    return bool(_SYNTHETIC_RE.search(code))


def is_single_module(code: str) -> bool:
    return (
        len(_MODULE_RE.findall(code)) == 1
        and len(_ENDMODULE_RE.findall(code)) == 1
    )


def estimate_tokens(spec: str, code: str) -> int:
    total_chars = len(spec) + len(code)
    return int(total_chars / 3.5)


def fast_filter(ex: dict) -> bool:
    code = ex['full_code']
    spec = ex['spec']
    if not spec or not code:
        return False
    if is_testbench(code):
        return False
    if is_synthetic(code):
        return False
    if not is_single_module(code):
        return False
    if estimate_tokens(spec, code) > 2048:
        return False
    return True


# ---------------------------------------------------------------------------
# Compilation check
# ---------------------------------------------------------------------------

def compile_check(code: str, timeout: float = 15.0) -> bool:
    with tempfile.TemporaryDirectory(prefix='verai_cc_') as d:
        src = Path(d) / 'design.v'
        out = Path(d) / 'out.vvp'
        src.write_text(code)
        try:
            cp = subprocess.run(
                ['iverilog', '-g2012', '-o', str(out), str(src)],
                capture_output=True, timeout=timeout,
            )
            return cp.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False


def _compile_worker(item: dict) -> tuple[dict, bool]:
    return item, compile_check(item['full_code'])


# ---------------------------------------------------------------------------
# Port parsing and differential testbench generation
# ---------------------------------------------------------------------------

def parse_ports(src: str) -> tuple[Optional[str], list, list]:
    """
    Return (module_name, inputs, outputs).
    Each entry is (width_expr_or_None, port_name).
    Handles both ANSI-style and non-ANSI (Verilog-1995) declarations.
    """
    name_m = re.search(r'\bmodule\s+(\w+)', src)
    if not name_m:
        return None, [], []
    module_name = name_m.group(1)

    inputs: list[tuple] = []
    outputs: list[tuple] = []
    seen: set[str] = set()

    # Match: (input|output) [reg|wire|logic|tri|signed|unsigned]* [WIDTH]? name
    pat = re.compile(
        r'\b(input|output)\b'
        r'(?:\s+(?:reg|wire|logic|tri|signed|unsigned))*'
        r'(?:\s*\[([^\]]*)\])?'
        r'\s+(\w+)',
        re.IGNORECASE,
    )
    for m in pat.finditer(src):
        direction = m.group(1).lower()
        width = m.group(2)      # None → 1-bit
        name = m.group(3)
        if name in seen:
            continue
        seen.add(name)
        entry = (width, name)
        if direction == 'input':
            inputs.append(entry)
        else:
            outputs.append(entry)

    return module_name, inputs, outputs


def _safe_width(width: Optional[str]) -> str:
    """Return a width bracket safe to use in a generated testbench."""
    if width is None:
        return ''
    # Simple numeric range like "7:0" – use directly
    if re.match(r'^\s*\d+\s*:\s*\d+\s*$', width):
        return f'[{width}]'
    # Parameterised or complex – fall back to 32-bit to avoid undefined params
    return '[31:0]'


def generate_diff_tb(src: str, n_cycles: int = DIFF_N_CYCLES) -> Optional[str]:
    """
    Build a Verilog testbench that instantiates OrigModule + MutModule with
    identical random inputs and prints MISMATCH:<n> if any output differs,
    else IDENTICAL.  Returns None if ports cannot be parsed.
    """
    _, inputs, outputs = parse_ports(src)
    if not inputs or not outputs:
        return None

    clk = next((n for _, n in inputs if re.match(r'^(clk|clock)$', n, re.I)), None)
    rst = next(
        (n for _, n in inputs
         if re.match(r'^(rst|reset|areset|rst_n|resetn|arst|arst_n)$', n, re.I)),
        None,
    )
    has_clk = clk is not None

    L = ['`timescale 1ns/1ps', 'module diff_tb;',
         '  integer mismatch = 0;', '  integer i;']

    for w, n in inputs:
        sw = _safe_width(w)
        L.append(f'  reg {sw} {n};')

    for w, n in outputs:
        sw = _safe_width(w)
        L.append(f'  wire {sw} dut_{n}, mut_{n};')

    dut_conn = ', '.join(
        [f'.{n}({n})' for _, n in inputs]
        + [f'.{n}(dut_{n})' for _, n in outputs]
    )
    mut_conn = ', '.join(
        [f'.{n}({n})' for _, n in inputs]
        + [f'.{n}(mut_{n})' for _, n in outputs]
    )
    L += [
        f'  OrigModule dut({dut_conn});',
        f'  MutModule  mut({mut_conn});',
    ]

    cmp = ' || '.join(f'(dut_{n} !== mut_{n})' for _, n in outputs)

    if has_clk:
        L.append(f'  always #5 {clk} = ~{clk};')
        L.append('  initial begin')
        for _, n in inputs:
            L.append(f'    {n} = 0;')
        if rst:
            L.append(f'    {rst} = 1;')
            L.append(f'    repeat(5) @(posedge {clk});')
            L.append(f'    {rst} = 0;')
        L.append(f'    for (i = 0; i < {n_cycles}; i = i + 1) begin')
        for _, n in inputs:
            if n != clk and n != rst:
                L.append(f'      {n} = $random;')
        L.append(f'      @(posedge {clk});')
        L.append('      #1;')
        L.append(f'      if ({cmp}) mismatch = mismatch + 1;')
        L.append('    end')
    else:
        L.append('  initial begin')
        for _, n in inputs:
            L.append(f'    {n} = 0;')
        L.append(f'    for (i = 0; i < {n_cycles}; i = i + 1) begin')
        for _, n in inputs:
            L.append(f'      {n} = $random;')
        L.append('      #10;')
        L.append(f'      if ({cmp}) mismatch = mismatch + 1;')
        L.append('    end')

    L += [
        "    if (mismatch > 0)",
        '      $display("MISMATCH:%0d", mismatch);',
        "    else",
        '      $display("IDENTICAL");',
        "    $finish;",
        "  end",
        "endmodule",
    ]
    return '\n'.join(L)


def diff_check(
    original_src: str,
    mutant_src: str,
    timeout: float = DIFF_TIMEOUT,
    n_cycles: int = DIFF_N_CYCLES,
) -> Optional[bool]:
    """
    Returns True if mutant behaves differently from original,
    False if identical, None if the check couldn't complete.
    """
    tb = generate_diff_tb(original_src, n_cycles=n_cycles)
    if tb is None:
        return None

    # Rename first module keyword only (preserves instantiation names)
    orig = re.sub(r'\bmodule\s+\w+\b', 'module OrigModule', original_src, count=1)
    mut  = re.sub(r'\bmodule\s+\w+\b', 'module MutModule',  mutant_src,  count=1)
    # Strip timescale directives from both to avoid conflicts
    orig = re.sub(r'`timescale[^\n]*\n', '', orig)
    mut  = re.sub(r'`timescale[^\n]*\n', '', mut)

    result = simulate(orig + '\n\n' + mut, tb, timeout=timeout)
    if not result.compiled:
        return None
    return 'MISMATCH' in result.stdout


# ---------------------------------------------------------------------------
# Stage caching helpers
# ---------------------------------------------------------------------------

def _stage_key(*parts) -> str:
    combined = json.dumps(list(parts), sort_keys=True, default=str)
    return hashlib.sha256(combined.encode()).hexdigest()[:12]


def _load_stage(cache_dir: Path, name: str, key: str):
    path = cache_dir / f"{name}_{key}.pkl"
    if path.exists():
        print(f"  [cache hit] {name} ← {path.name}")
        with path.open("rb") as f:
            return pickle.load(f)
    return None


def _save_stage(cache_dir: Path, name: str, key: str, data) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{name}_{key}.pkl"
    with path.open("wb") as f:
        pickle.dump(data, f)
    print(f"  [cache] saved {name} → {path.name}")


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def stage_download() -> list[dict]:
    from datasets import load_dataset
    print("Downloading ESCAD/OpenRTLSet …")
    ds = load_dataset(DATASET_ID, split='train')
    items = [
        {'full_code': ex['full_code'], 'spec': ex['llm_response'].strip()}
        for ex in ds
    ]
    print(f"  downloaded: {len(items):,}")
    return items


def stage_fast_filter(items: list[dict]) -> list[dict]:
    kept = [ex for ex in tqdm(items, desc='fast-filter')]
    kept = [ex for ex in items if fast_filter(ex)]
    print(f"  fast-filter: {len(kept):,} / {len(items):,}")
    return kept


def stage_compile_check(items: list[dict], workers: int) -> list[dict]:
    kept = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_compile_worker, ex): ex for ex in items}
        for fut in tqdm(as_completed(futs), total=len(futs), desc='compile-check'):
            ex, ok = fut.result()
            if ok:
                kept.append(ex)
    print(f"  compile-check: {len(kept):,} / {len(items):,}")
    return kept


def stage_dedup(items: list[dict], threshold: float) -> list[dict]:
    lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
    kept = []
    for idx, ex in enumerate(tqdm(items, desc='dedup')):
        mh = make_minhash(ex['full_code'])
        key = str(idx)
        if not lsh.query(mh):
            lsh.insert(key, mh)
            kept.append(ex)
    print(f"  dedup: {len(kept):,} / {len(items):,} (threshold={threshold})")
    return kept


def stage_leakage(
    items: list[dict],
    verilogeval_dir: Path,
    threshold: float,
) -> tuple[list[dict], int]:
    # Build LSH index from VerilogEval reference solutions
    ref_lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
    ref_count = 0
    for prob_dir in sorted(verilogeval_dir.iterdir()):
        ref_file = prob_dir / 'reference.v'
        if ref_file.exists():
            mh = make_minhash(ref_file.read_text())
            ref_lsh.insert(f'ref_{ref_count}', mh)
            ref_count += 1

    kept = []
    dropped = 0
    for ex in tqdm(items, desc='leakage-filter'):
        code = ex['full_code']
        spec = ex['spec']
        # HDLBits name/comment check
        if re.search(r'hdlbits', code + spec, re.IGNORECASE):
            dropped += 1
            continue
        # Near-duplicate of VerilogEval reference
        mh = make_minhash(code)
        if ref_lsh.query(mh):
            dropped += 1
            continue
        kept.append(ex)

    print(f"  leakage-filter: {len(kept):,} / {len(items):,}  (dropped {dropped})")
    return kept, dropped


def stage_mutants(
    items: list[dict],
    operators: list[str],
    max_per_op: int,
    max_per_module: int,
    seed: int,
) -> list[dict]:
    """Generate (spec, buggy_code, correct_code, operator) candidate records."""
    candidates = []
    rng = random.Random(seed)
    for ex in tqdm(items, desc='mutants'):
        code = ex['full_code']
        mutants = generate_mutants(
            code,
            operators=operators,
            seed=rng.randint(0, 2**31),
            max_per_operator=max_per_op,
        )
        kept = 0
        # Shuffle so we don't always pick the first operator
        rng.shuffle(mutants)
        for m in mutants:
            if kept >= max_per_module:
                break
            candidates.append({
                'spec': ex['spec'],
                'buggy_code': m.source,
                'correct_code': code,
                'operator': m.spec.operator,
                'mutation_location': m.spec.location,
                'original_text': m.spec.original_text,
                'mutated_text': m.spec.mutated_text,
            })
            kept += 1

    print(f"  mutants generated: {len(candidates):,} from {len(items):,} modules")
    op_counts: dict[str, int] = defaultdict(int)
    for c in candidates:
        op_counts[c['operator']] += 1
    for op in sorted(op_counts):
        print(f"    {op}: {op_counts[op]:,}")
    return candidates


def _diff_worker_indexed(args: tuple) -> tuple[int, dict, Optional[bool]]:
    idx, item, timeout, n_cycles = args
    result = diff_check(
        item['correct_code'], item['buggy_code'],
        timeout=timeout, n_cycles=n_cycles,
    )
    return idx, item, result


def stage_diff_check(
    candidates: list[dict],
    workers: int,
    timeout: float,
    n_cycles: int,
    target_pairs: int,
    seed: int,
    cache_dir: Path,
    stage_key: str,
    resume: bool = False,
) -> list[dict]:
    """Run differential check in parallel; support --resume after interruption."""
    rng = random.Random(seed)
    rng.shuffle(candidates)

    progress_path = cache_dir / f"diff_progress_{stage_key}.jsonl"
    cache_dir.mkdir(parents=True, exist_ok=True)

    done_set: set[int] = set()
    kept: list[dict] = []
    skipped = 0

    if resume and progress_path.exists():
        with progress_path.open() as pf:
            for line in pf:
                try:
                    rec = json.loads(line.strip())
                    idx = rec["idx"]
                    result = rec["result"]
                    if idx < len(candidates):
                        if result is True:
                            kept.append(candidates[idx])
                        elif result is None:
                            skipped += 1
                        done_set.add(idx)
                except (json.JSONDecodeError, KeyError):
                    pass
        print(f"  resuming diff-check: {len(done_set)} already done, "
              f"{len(kept)} passing so far")

    if len(kept) >= target_pairs:
        print(f"  target already reached ({len(kept)} pairs), skipping diff-check")
        return kept

    pending = [(i, c) for i, c in enumerate(candidates) if i not in done_set]
    total = len(candidates)

    with progress_path.open("a") as pf:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            args_iter = ((i, c, timeout, n_cycles) for i, c in pending)
            futs = {pool.submit(_diff_worker_indexed, a): a for a in args_iter}
            bar = tqdm(as_completed(futs), total=len(pending), desc='diff-check')
            for fut in bar:
                if len(kept) >= target_pairs:
                    bar.set_postfix(status='target reached')
                    break
                idx, item, is_diff = fut.result()
                pf.write(json.dumps({"idx": idx, "result": is_diff}) + "\n")
                pf.flush()
                if is_diff is True:
                    kept.append(item)
                elif is_diff is None:
                    skipped += 1
            bar.close()

    print(f"  diff-check: {len(kept):,} passed / {total:,} candidates  "
          f"(skipped/failed={skipped})")
    op_counts: dict[str, int] = defaultdict(int)
    for c in kept:
        op_counts[c['operator']] += 1
    print("  final per-operator:")
    for op in sorted(op_counts):
        print(f"    {op}: {op_counts[op]:,}")
    return kept


def stage_write(
    items: list[dict],
    out_dir: Path,
    valid_frac: float,
    seed: int,
) -> tuple[int, int]:
    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)

    n_valid = max(1, int(len(shuffled) * valid_frac))
    valid_set = shuffled[:n_valid]
    train_set = shuffled[n_valid:]

    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split in [('train', train_set), ('valid', valid_set)]:
        path = out_dir / f'{split_name}.jsonl'
        with path.open('w') as f:
            for ex in split:
                record = _format_example(ex)
                f.write(json.dumps(record) + '\n')
        print(f"  wrote {len(split):,} → {path}")

    return len(train_set), len(valid_set)


def _format_example(ex: dict) -> dict:
    """Format one (spec, buggy, correct) triple as an mlx-lm chat record."""
    user = USER_TEMPLATE.format(spec=ex['spec'], buggy_code=ex['buggy_code'])
    return {
        'messages': [
            {'role': 'system',    'content': SYSTEM_PROMPT},
            {'role': 'user',      'content': user},
            {'role': 'assistant', 'content': f"```verilog\n{ex['correct_code']}\n```"},
        ]
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--holdout',
        default=HOLDOUT_DEFAULT,
        help='Comma-separated operators to exclude from training',
    )
    parser.add_argument('--pre-sample', type=int, default=PRE_SAMPLE_DEFAULT,
                        help='Max modules to compile-check (0 = no limit)')
    parser.add_argument('--target-pairs', type=int, default=TARGET_PAIRS_DEFAULT,
                        help='Stop diff-check once this many pairs confirmed')
    parser.add_argument('--workers', type=int, default=4,
                        help='Parallel workers for compile + diff checks')
    parser.add_argument('--diff-timeout', type=float, default=DIFF_TIMEOUT)
    parser.add_argument('--diff-cycles', type=int, default=DIFF_N_CYCLES)
    parser.add_argument('--max-per-module', type=int, default=MAX_MUTANTS_PER_MODULE)
    parser.add_argument('--max-per-op', type=int, default=MAX_MUTANTS_PER_OP_PER_MODULE)
    parser.add_argument('--valid-frac', type=float, default=VALID_FRAC)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--out-dir', default='data')
    parser.add_argument('--cache-dir', default='data/cache',
                        help='Directory for stage caches (stages 1-7)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume diff-check from the last interruption point')
    args = parser.parse_args()

    holdout = [op.strip() for op in args.holdout.split(',') if op.strip()]
    all_ops = all_operator_names()
    train_ops = [op for op in all_ops if op not in holdout]

    print("=" * 60)
    print("VerAI training data builder")
    print(f"  dataset:        {DATASET_ID}")
    print(f"  all operators:  {all_ops}")
    print(f"  holdout:        {holdout}")
    print(f"  train ops:      {train_ops}")
    print(f"  pre-sample:     {args.pre_sample or 'unlimited'}")
    print(f"  target pairs:   {args.target_pairs}")
    print(f"  workers:        {args.workers}")
    print(f"  cache dir:      {args.cache_dir}")
    print(f"  resume:         {args.resume}")
    print("=" * 60)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    verilogeval_dir = data_dir / 'verilogeval'

    # Compute per-stage cache keys (each depends on all upstream params).
    s1_key = _stage_key(DATASET_ID)
    s2_key = s1_key                  # fast_filter has no configurable params
    s3_key = _stage_key(s2_key, args.pre_sample, args.seed)
    s4_key = s3_key                  # compile-check adds no configurable params
    s5_key = _stage_key(s4_key, DEDUP_THRESHOLD)
    s6_key = _stage_key(s5_key, LEAKAGE_THRESHOLD, str(verilogeval_dir.exists()))
    s7_key = _stage_key(s6_key, sorted(train_ops), args.max_per_op,
                        args.max_per_module, args.seed)

    # Stage 1: download
    print("\n[1] download")
    raw = _load_stage(cache_dir, "s1_download", s1_key)
    if raw is None:
        raw = stage_download()
        _save_stage(cache_dir, "s1_download", s1_key, raw)

    # Stage 2: fast filter
    print("\n[2] fast-filter")
    filtered = _load_stage(cache_dir, "s2_filtered", s2_key)
    if filtered is None:
        filtered = stage_fast_filter(raw)
        _save_stage(cache_dir, "s2_filtered", s2_key, filtered)
    n_fast_filtered = len(filtered)

    # Stage 3: pre-sample before expensive compilation
    print("\n[3] pre-sample")
    presampled = _load_stage(cache_dir, "s3_presampled", s3_key)
    if presampled is None:
        if args.pre_sample and len(filtered) > args.pre_sample:
            rng = random.Random(args.seed)
            presampled = rng.sample(filtered, args.pre_sample)
            print(f"  pre-sample: kept {len(presampled):,} / {n_fast_filtered:,} (seed={args.seed})")
        else:
            presampled = filtered
            print(f"  pre-sample: no sampling needed ({len(presampled):,})")
        _save_stage(cache_dir, "s3_presampled", s3_key, presampled)

    # Stage 4: compilation check
    print("\n[4] compile-check")
    compiled = _load_stage(cache_dir, "s4_compiled", s4_key)
    if compiled is None:
        compiled = stage_compile_check(presampled, workers=args.workers)
        _save_stage(cache_dir, "s4_compiled", s4_key, compiled)

    # Stage 5: dedup
    print("\n[5] dedup")
    deduped = _load_stage(cache_dir, "s5_deduped", s5_key)
    if deduped is None:
        deduped = stage_dedup(compiled, threshold=DEDUP_THRESHOLD)
        _save_stage(cache_dir, "s5_deduped", s5_key, deduped)

    # Stage 6: leakage filter
    print("\n[6] leakage-filter")
    s6_cache = _load_stage(cache_dir, "s6_clean", s6_key)
    if s6_cache is None:
        if verilogeval_dir.exists():
            clean, n_leaked = stage_leakage(deduped, verilogeval_dir, LEAKAGE_THRESHOLD)
        else:
            print(f"  WARNING: {verilogeval_dir} not found — skipping leakage filter")
            clean, n_leaked = deduped, 0
        _save_stage(cache_dir, "s6_clean", s6_key, (clean, n_leaked))
    else:
        clean, n_leaked = s6_cache

    # Stage 7: generate mutants
    print("\n[7] mutants")
    candidates = _load_stage(cache_dir, "s7_candidates", s7_key)
    if candidates is None:
        candidates = stage_mutants(
            clean, train_ops,
            max_per_op=args.max_per_op,
            max_per_module=args.max_per_module,
            seed=args.seed,
        )
        _save_stage(cache_dir, "s7_candidates", s7_key, candidates)

    # Stage 8: differential check
    print("\n[8] diff-check")
    passing = stage_diff_check(
        candidates,
        workers=args.workers,
        timeout=args.diff_timeout,
        n_cycles=args.diff_cycles,
        target_pairs=args.target_pairs,
        seed=args.seed,
        cache_dir=cache_dir,
        stage_key=s7_key,
        resume=args.resume,
    )

    # Stage 9: write output
    print("\n[9] write output")
    n_train, n_valid = stage_write(passing, out_dir, args.valid_frac, args.seed)

    # Yield summary
    n_presampled = len(presampled)
    print("\n" + "=" * 60)
    print("YIELD SUMMARY")
    print(f"  downloaded:          {len(raw):>8,}")
    print(f"  fast-filter:         {n_fast_filtered:>8,}  "
          f"({100*n_fast_filtered/max(len(raw),1):.1f}% of downloaded)")
    print(f"  pre-sample:          {n_presampled:>8,}  "
          + (f"(sampled from {n_fast_filtered:,})" if n_presampled < n_fast_filtered else "(no sampling)"))
    print(f"  compile-check:       {len(compiled):>8,}  "
          f"({100*len(compiled)/max(n_presampled,1):.1f}% of pre-sampled)")
    print(f"  dedup:               {len(deduped):>8,}  "
          f"({100*len(deduped)/max(len(compiled),1):.1f}% of compiled)")
    print(f"  leakage-dropped:     {n_leaked:>8,}")
    print(f"  after leakage:       {len(clean):>8,}")
    print(f"  mutants (cands):     {len(candidates):>8,}")
    print(f"  diff-check passed:   {len(passing):>8,}  "
          f"({100*len(passing)/max(len(candidates),1):.1f}% of candidates)")
    print(f"  train:               {n_train:>8,}")
    print(f"  valid:               {n_valid:>8,}")
    print("=" * 60)

    # Show 2 random training examples
    if passing:
        rng = random.Random(args.seed + 1)
        samples = rng.sample(passing, min(2, len(passing)))
        print("\nRANDOM TRAINING EXAMPLES")
        for idx, ex in enumerate(samples, 1):
            print(f"\n--- Example {idx} (operator: {ex['operator']}) ---")
            rec = _format_example(ex)
            user_msg = rec['messages'][1]['content']
            asst_msg = rec['messages'][2]['content']
            print("USER (truncated to 600 chars):")
            print(user_msg[:600])
            print("ASSISTANT (truncated to 300 chars):")
            print(asst_msg[:300])
            print(f"  mutation: {ex['original_text']!r} → {ex['mutated_text']!r}"
                  f" at {ex['mutation_location']}")


if __name__ == '__main__':
    main()
