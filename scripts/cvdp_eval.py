#!/usr/bin/env python3
"""
CVDP benchmark adapter: runs CVDP debugging problems natively with cocotb + Icarus Verilog.

Usage:
  # Sanity check: verify buggy code fails (no model needed)
  python scripts/cvdp_eval.py --mode sanity

  # Smoke test: 3 problems with a local model
  python scripts/cvdp_eval.py --model mlx://... --adapter-path adapters/... --smoke 3

  # Full eval: all 35 problems
  python scripts/cvdp_eval.py --model mlx://... --adapter-path adapters/...

  # Opus smoke test: 5 problems
  python scripts/cvdp_eval.py --model claude-opus-4-8 --smoke 5
"""

import os
import sys
import json
import time
import shutil
import signal
import tempfile
import subprocess
import argparse
import re
from pathlib import Path
from datetime import datetime, timezone

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

RESULTS_DIR = Path(__file__).parent.parent / "results"
RUNS_DIR = Path(__file__).parent.parent / "data" / "cvdp_runs"


def load_problems():
    from datasets import load_dataset
    ds = load_dataset(
        'nvidia/cvdp-benchmark-dataset',
        'cvdp_nonagentic_code_generation_no_commercial',
        split='eval'
    )
    problems = [r for r in ds if 'cid016' in r.get('categories', [])]
    return problems


def setup_workdir(problem, rtl_files, base_dir=None):
    """Create a temp dir with RTL + harness files."""
    safe_id = problem['id'][:30].replace('/', '_')
    tmpdir = Path(tempfile.mkdtemp(dir=base_dir, prefix=f'cvdp_{safe_id}_'))

    # Write RTL files
    for rel_path, content in rtl_files.items():
        p = tmpdir / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)

    # Write harness files (skip docker-compose)
    for rel_path, content in problem['harness']['files'].items():
        if 'docker-compose' in rel_path:
            continue
        p = tmpdir / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)

    return tmpdir


def parse_env_file(env_path, tmpdir):
    """Parse .env file, replacing Docker /code/ paths with tmpdir."""
    env = {}
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, val = line.split('=', 1)
        key = key.strip()
        val = val.strip()
        # Replace /code/ path prefix (Docker mount) with actual tmpdir
        val = val.replace('/code/', str(tmpdir) + '/')
        env[key] = val
    return env


def run_test(problem, rtl_files, timeout=120):
    """Run cocotb/iverilog test for a problem. Returns (passed, output_str)."""
    tmpdir = setup_workdir(problem, rtl_files)
    try:
        env_path = tmpdir / 'src' / '.env'
        if not env_path.exists():
            return False, "ERROR: src/.env not found in harness files"

        env = dict(os.environ)
        env.update(parse_env_file(env_path, tmpdir))
        env['PYTHONPATH'] = str(tmpdir / 'src')
        # Disable wave output (no dump dir in temp)
        env.pop('WAVE', None)

        result = subprocess.run(
            [sys.executable, '-m', 'pytest', '-s',
             str(tmpdir / 'src' / 'test_runner.py'), '-v', '--tb=short'],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(tmpdir)
        )
        passed = result.returncode == 0
        output = (result.stdout or '') + (result.stderr or '')
        return passed, output
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT (>120s)"
    except Exception as e:
        return False, f"ERROR: {e}"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


CVDP_SYSTEM = (
    "You are an expert RTL designer. When given a buggy SystemVerilog module with a "
    "description of the failures, output the complete corrected module — nothing else. "
    "Return only the fixed code inside a single fenced code block:\n"
    "```systemverilog\n<corrected module here>\n```\n"
    "Do not explain; output only the code block."
)


def format_prompt(problem):
    """Format CVDP problem into a model prompt using the benchmark's own content."""
    rtl_files = problem['input']['context']
    out_files = list(problem['output']['context'].keys())

    code_section = ""
    for rel_path, content in rtl_files.items():
        code_section += f"```systemverilog\n// File: {rel_path}\n{content.strip()}\n```\n\n"

    if len(out_files) == 1:
        fix_instruction = (
            f"Return the complete fixed SystemVerilog code for `{out_files[0]}` "
            "in a single ```systemverilog``` code block."
        )
    else:
        out_list = ", ".join(f"`{f}`" for f in out_files)
        fix_instruction = (
            f"Return the complete fixed code for: {out_list}. "
            "Use one ```systemverilog``` block per file."
        )

    return (
        f"{problem['input']['prompt']}\n\n"
        f"## Buggy RTL Code\n\n"
        f"{code_section}"
        f"## Your Task\n\n"
        f"Identify and fix all bugs described above. {fix_instruction}"
    )


def extract_code_blocks(text):
    """Extract systemverilog/verilog code blocks from model response."""
    patterns = [
        r'```(?:systemverilog|verilog|sv)\n(.*?)```',
        r'```\n(.*?)```',
    ]
    for pattern in patterns:
        blocks = re.findall(pattern, text, re.DOTALL)
        if blocks:
            return [b.strip() for b in blocks]
    # Fallback: bare module...endmodule
    m = re.search(r'(module\s+\w+.*?endmodule)', text, re.DOTALL)
    if m:
        return [m.group(1).strip()]
    return []


def _load_api_key():
    """Load ANTHROPIC_API_KEY from ~/verai/.env if not already in environment."""
    if os.environ.get('ANTHROPIC_API_KEY'):
        return
    env_path = Path.home() / 'verai' / '.env'
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith('ANTHROPIC_API_KEY') and '=' in line:
                os.environ['ANTHROPIC_API_KEY'] = line.split('=', 1)[1].strip()
                return


def call_model(model_name, prompt, adapter_path=None):
    """Call a model and return (response_text, error_str)."""
    if model_name.startswith('claude-'):
        _load_api_key()
        return _call_claude(model_name, prompt)
    elif model_name.startswith('mlx://'):
        return _call_mlx(model_name, prompt, adapter_path)
    else:
        return None, f"Unknown model type: {model_name}"


def _call_claude(model_name, prompt):
    try:
        import anthropic
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=model_name,
            max_tokens=4096,
            system=CVDP_SYSTEM,
            messages=[{'role': 'user', 'content': prompt}]
        )
        return msg.content[0].text, None
    except Exception as e:
        return None, str(e)


def _call_mlx(model_name, prompt, adapter_path=None):
    """Call a local MLX model using the same Model interface as the main eval."""
    try:
        from mlx_lm import load, generate
        model_path = model_name[len('mlx://'):]
        model, tokenizer = load(model_path, adapter_path=adapter_path)

        messages = [
            {"role": "system", "content": CVDP_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        if hasattr(tokenizer, 'apply_chat_template'):
            full_prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            full_prompt = f"{CVDP_SYSTEM}\n\n{prompt}\n\nAssistant:"

        response = generate(model, tokenizer, prompt=full_prompt,
                            max_tokens=4096, verbose=False)
        return response, None
    except Exception as e:
        return None, str(e)


# Cache for loaded MLX models (avoid reloading between problems)
_mlx_cache: dict = {}


def call_model_cached(model_name, prompt, adapter_path=None):
    """Like call_model but caches the loaded MLX model across calls."""
    if model_name.startswith('claude-'):
        _load_api_key()
        return _call_claude(model_name, prompt)
    elif model_name.startswith('mlx://'):
        return _call_mlx_cached(model_name, prompt, adapter_path)
    return None, f"Unknown model type: {model_name}"


def _call_mlx_cached(model_name, prompt, adapter_path=None):
    try:
        from mlx_lm import load, generate
        cache_key = (model_name, adapter_path)
        if cache_key not in _mlx_cache:
            model_path = model_name[len('mlx://'):]
            model, tokenizer = load(model_path, adapter_path=adapter_path)
            _mlx_cache[cache_key] = (model, tokenizer)
        model, tokenizer = _mlx_cache[cache_key]

        messages = [
            {"role": "system", "content": CVDP_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        if hasattr(tokenizer, 'apply_chat_template'):
            full_prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            full_prompt = f"{CVDP_SYSTEM}\n\n{prompt}\n\nAssistant:"

        response = generate(model, tokenizer, prompt=full_prompt,
                            max_tokens=4096, verbose=False)
        return response, None
    except Exception as e:
        return None, str(e)


def run_sanity_check(problems, verbose=False):
    """
    Sanity check phase 1: all 35 buggy inputs should FAIL their own tests.
    Returns list of result dicts.
    """
    print(f"\n{'='*60}")
    print("HARNESS SANITY CHECK — Buggy code should fail all 35 tests")
    print(f"{'='*60}\n")

    results = []
    for i, prob in enumerate(problems):
        prob_id = prob['id']
        buggy_files = prob['input']['context']
        t0 = time.time()
        passed, output = run_test(prob, buggy_files)
        elapsed = time.time() - t0

        status = "UNEXPECTED PASS" if passed else "FAIL (expected)"
        marker = "⚠️  PROBLEM" if passed else "✓"
        print(f"[{i+1:2d}/35] {marker} {prob_id[:55]:55s} {elapsed:.1f}s — {status}")
        if verbose and passed:
            print(f"       Output: {output[:300]}")

        results.append({
            'id': prob_id,
            'buggy_passed': passed,
            'elapsed': elapsed,
            'output_snippet': output[:500],
        })

    n_fail = sum(1 for r in results if not r['buggy_passed'])
    n_unexpected = sum(1 for r in results if r['buggy_passed'])
    print(f"\nSanity check complete: {n_fail}/35 buggy versions correctly fail")
    if n_unexpected:
        print(f"⚠️  {n_unexpected} problems had UNEXPECTED PASSES — excluded from eval:")
        for r in results:
            if r['buggy_passed']:
                print(f"   {r['id']}")
    return results


def run_eval(problems, model_name, adapter_path=None, smoke=None, results_path=None):
    """
    Run model evaluation on CVDP problems.
    Returns list of result dicts.
    """
    if smoke:
        problems = problems[:smoke]
        print(f"\n{'='*60}")
        print(f"SMOKE TEST ({smoke} problems) — {model_name}")
        print(f"{'='*60}\n")
    else:
        print(f"\n{'='*60}")
        print(f"FULL EVAL ({len(problems)} problems) — {model_name}")
        print(f"{'='*60}\n")

    results = []
    for i, prob in enumerate(problems):
        prob_id = prob['id']
        out_files = list(prob['output']['context'].keys())
        prompt = format_prompt(prob)

        t0 = time.time()
        response, err = call_model_cached(model_name, prompt, adapter_path)
        gen_time = time.time() - t0

        if err or not response:
            print(f"[{i+1:2d}] ✗ {prob_id[:55]:55s} — MODEL ERROR: {err}")
            results.append({
                'id': prob_id, 'status': 'model_error', 'error': err,
                'passed': False, 'gen_time': gen_time,
            })
            continue

        # Extract code blocks from response
        blocks = extract_code_blocks(response)
        if not blocks:
            print(f"[{i+1:2d}] ✗ {prob_id[:55]:55s} — NO CODE BLOCK")
            results.append({
                'id': prob_id, 'status': 'no_code', 'response': response[:200],
                'passed': False, 'gen_time': gen_time,
            })
            continue

        # Build the RTL file dict for testing
        if len(out_files) == 1:
            fixed_files = {out_files[0]: blocks[0]}
        else:
            # Multi-file: try to match blocks to files
            fixed_files = {}
            for j, fname in enumerate(out_files):
                if j < len(blocks):
                    fixed_files[fname] = blocks[j]
                else:
                    fixed_files[fname] = blocks[-1]  # reuse last

        # Also include non-output input files (context-only files the test may need)
        all_rtl = dict(prob['input']['context'])
        all_rtl.update(fixed_files)  # fixed files override buggy ones

        t1 = time.time()
        passed, test_output = run_test(prob, all_rtl)
        test_time = time.time() - t1

        status = 'pass' if passed else 'fail'
        marker = "✓" if passed else "✗"
        print(f"[{i+1:2d}] {marker} {prob_id[:55]:55s}  gen={gen_time:.1f}s test={test_time:.1f}s")

        results.append({
            'id': prob_id,
            'status': status,
            'passed': passed,
            'gen_time': gen_time,
            'test_time': test_time,
            'response_snippet': response[:300],
            'test_output_snippet': test_output[:2000],
        })

        # Save intermediate results
        if results_path:
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)

    n_pass = sum(1 for r in results if r.get('passed'))
    n_total = len(results)
    print(f"\nResult: {n_pass}/{n_total} passed ({100*n_pass/n_total:.1f}%)")
    return results


def main():
    parser = argparse.ArgumentParser(description='CVDP benchmark evaluation')
    parser.add_argument('--mode', choices=['sanity', 'eval'], default='eval')
    parser.add_argument('--model', help='Model: claude-opus-4-8 or mlx://...')
    parser.add_argument('--adapter-path', help='LoRA adapter path for MLX models')
    parser.add_argument('--smoke', type=int, help='Only run N problems (smoke test)')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()

    print("Loading CVDP problems...")
    problems = load_problems()
    print(f"Loaded {len(problems)} debugging problems")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode == 'sanity':
        sanity_results = run_sanity_check(problems, verbose=args.verbose)
        sanity_path = RUNS_DIR / 'sanity_check.json'
        with open(sanity_path, 'w') as f:
            json.dump(sanity_results, f, indent=2)
        print(f"\nSanity results saved to {sanity_path}")
        return

    if not args.model:
        parser.error("--model required for eval mode")

    # Determine results filename
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    model_slug = args.model.replace('/', '_').replace(':', '_').replace('mlx://', 'mlx_')
    smoke_tag = f'_smoke{args.smoke}' if args.smoke else ''
    results_path = RUNS_DIR / f'{ts}_{model_slug}{smoke_tag}.json'

    eval_results = run_eval(
        problems,
        model_name=args.model,
        adapter_path=args.adapter_path,
        smoke=args.smoke,
        results_path=results_path,
    )

    with open(results_path, 'w') as f:
        json.dump(eval_results, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == '__main__':
    main()
