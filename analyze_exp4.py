"""Exp4 causal-control analysis — functional (LLM) vs physical (vision) repair.

The paper's causal test of Nikankin. Reads exp4 transfer results (E1=vision,
signal/real task) and reports `recovery` by placement × arm:

  functional (place=llm)    : repair on the shared backbone
  physical   (place=vision) : repair on the vision encoder (disjoint from the
                              language pathway that the E2=language repair uses)

Key contrast = the transfer-arm recovery gap (llm − vision). If functional
sharing (not physical parameter overlap) is what enables crossing, then
llm+transfer recovers while vision+transfer does not, AND both within arms
recover (so vision failure is a crossing failure, not un-repairability).

Usage: python3 analyze_exp4.py results/exp4/*.json
"""
import json, sys, glob
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


def load(paths):
    rows = []
    for p in paths:
        if "QUEUE_DONE" in p:
            continue
        t = Path(p).read_text().strip()
        if not t:
            continue
        try:
            rows.append(json.loads(t))
        except json.JSONDecodeError:
            pass
    return rows


def fmt(v):
    if not v:
        return "   —   "
    if len(v) == 1:
        return f"{v[0]:+.3f} (n=1)"
    return f"{mean(v):+.3f} ± {pstdev(v):.3f} (n={len(v)})"


def main():
    paths = sys.argv[1:] or glob.glob("results/exp4/*.json")
    rows = load(paths)
    print(f"loaded {len(rows)} exp4 runs\n")

    by = defaultdict(list)
    for r in rows:
        if r.get("recovery") is not None:
            by[(r.get("place"), r.get("repair_arm"))].append(r["recovery"])

    print("=== recovery by placement × arm (E1=vision, signal/real) ===")
    print(f"  {'place':10}{'transfer':>24}{'within':>24}{'scrambled':>24}")
    for place in ("llm", "vision"):
        cells = [fmt(by.get((place, a), [])) for a in ("transfer", "within", "scrambled")]
        label = "llm(func)" if place == "llm" else "vision(phys)"
        print(f"  {label:10}{cells[0]:>24}{cells[1]:>24}{cells[2]:>24}")

    # The causal figure: transfer-arm gap functional − physical
    lt = by.get(("llm", "transfer"), [])
    vt = by.get(("vision", "transfer"), [])
    print("\n=== CAUSAL CONTRAST (transfer arm) ===")
    print(f"  functional (llm)    transfer recovery: {fmt(lt)}")
    print(f"  physical   (vision) transfer recovery: {fmt(vt)}")
    if lt and vt:
        gap = mean(lt) - mean(vt)
        print(f"  gap (functional − physical) = {gap:+.3f}")
        print("  Prediction: gap >> 0 → functional sharing (not physical "
              "parameter overlap) enables cross-modal repair transfer.")
    # sanity: within arms should both recover (else vision failure is un-repairability)
    lw, vw = by.get(("llm", "within"), []), by.get(("vision", "within"), [])
    print("\n  control — within-arm recovery (both should be high):")
    print(f"    llm within:    {fmt(lw)}")
    print(f"    vision within: {fmt(vw)}   <- if high, vision transfer-failure is "
          "a CROSSING failure, not un-repairability")


if __name__ == "__main__":
    main()
