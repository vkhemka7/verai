#!/usr/bin/env python3
"""
Smoke test: ask a model to write a 4-to-1 mux, then compile and simulate it.
Uses the Anthropic API if ANTHROPIC_API_KEY is set, otherwise writes a known-good
mux inline to verify just the sim pipeline.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from verai.sim import simulate
from verai.model import Model, extract_verilog

MUX_SPEC = """\
Design a 4-to-1 multiplexer in Verilog.

Module name: mux4
Ports:
  - input  [3:0] in   (four 1-bit inputs packed into a bus)
  - input  [1:0] sel  (2-bit select)
  - output        out  (selected input bit)

sel=00 selects in[0], sel=01 selects in[1], sel=10 selects in[2], sel=11 selects in[3].
"""

KNOWN_GOOD_MUX = """\
module mux4(
  input  [3:0] in,
  input  [1:0] sel,
  output       out
);
  assign out = in[sel];
endmodule
"""

MUX_TESTBENCH = """\
`timescale 1ns/1ps
module tb;
  reg [3:0] in;
  reg [1:0] sel;
  wire out;

  mux4 dut(.in(in), .sel(sel), .out(out));

  integer errors;
  integer i;
  initial begin
    errors = 0;
    for (i = 0; i < 16; i = i + 1) begin
      in  = i[3:0];
      sel = 2'd0; #5;
      if (out !== in[0]) begin
        $display("FAIL sel=0 in=%b expected %b got %b", in, in[0], out);
        errors = errors + 1;
      end
      sel = 2'd1; #5;
      if (out !== in[1]) begin
        $display("FAIL sel=1 in=%b expected %b got %b", in, in[1], out);
        errors = errors + 1;
      end
      sel = 2'd2; #5;
      if (out !== in[2]) begin
        $display("FAIL sel=2 in=%b expected %b got %b", in, in[2], out);
        errors = errors + 1;
      end
      sel = 2'd3; #5;
      if (out !== in[3]) begin
        $display("FAIL sel=3 in=%b expected %b got %b", in, in[3], out);
        errors = errors + 1;
      end
    end
    if (errors == 0) $display("PASS: all mux4 tests passed");
    else $display("FAIL: %0d errors", errors);
    $finish;
  end
endmodule
"""


def run_smoke_test():
    api_key = os.environ.get("ANTHROPIC_API_KEY")

    if api_key:
        print("Using Anthropic API (claude-haiku-4-5-20251001) for smoke test...")
        model = Model.from_name("claude-haiku-4-5-20251001")
        result = model.fix(
            spec=MUX_SPEC,
            buggy_code="// No existing implementation — write from scratch.",
            max_new_tokens=512,
        )
        print(f"Model latency: {result.latency_s:.2f}s")
        if result.error:
            print(f"Model error: {result.error}")
            print("Falling back to known-good mux...")
            verilog_src = KNOWN_GOOD_MUX
        elif not result.extracted_code:
            print("WARNING: could not extract code block from response")
            print("Raw response:\n", result.raw_response[:500])
            print("Falling back to known-good mux...")
            verilog_src = KNOWN_GOOD_MUX
        else:
            verilog_src = result.extracted_code
            print(f"Extracted {len(verilog_src)} chars of Verilog")
    else:
        print("No ANTHROPIC_API_KEY set — using known-good mux to test sim pipeline")
        verilog_src = KNOWN_GOOD_MUX

    print("\n--- Generated/provided Verilog ---")
    print(verilog_src)
    print("--- End Verilog ---\n")

    print("Simulating against mux4 testbench...")
    sim = simulate(verilog_src, MUX_TESTBENCH, timeout=15.0)

    print(f"compiled:       {sim.compiled}")
    print(f"passed:         {sim.passed}")
    print(f"timed_out:      {sim.timed_out}")
    print(f"mismatch_count: {sim.mismatch_count}")
    if sim.stdout:
        print(f"stdout:\n{sim.stdout.strip()}")
    if sim.stderr:
        print(f"stderr:\n{sim.stderr.strip()}")

    if sim.compiled and sim.passed:
        print("\n✓ Smoke test PASSED")
        return 0
    else:
        print(f"\n✗ Smoke test FAILED: {sim.error_summary}")
        return 1


if __name__ == "__main__":
    sys.exit(run_smoke_test())
