"""Gated Exp1 locus analysis (Gate G1).

analyze.py pools interpretable and uninterpretable cells, so its conflict-vs-
compatible averages are contaminated by cells where skill A never learned (the
"forgetting" there is failure-to-learn, not conflict interference). Per the
plan's learnability gate, a cell is only interpretable if skill A was genuinely
acquired. This pass keeps ONLY rows with learnable==True (skill A reached the
gate with a non-collapsed distribution) and reports:

  - locus table (conflict arm) by (entry, place), per rank tier and pooled;
  - conflict-vs-compatible gap per place with bootstrap 95% CI;
  - how many cells pass/fail the gate, by place (the funneling evidence:
    vision/projector should fail the gate far more often than llm).

Usage: python3 analyze_gated.py results/exp1-core/*.json
Std-lib only (+ numpy for the bootstrap).
"""
import json, sys, glob
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
import numpy as np


def load(paths):
    rows = []
    for p in paths:
        txt = Path(p).read_text().strip()
        if not txt:
            continue
        try:
            d = json.loads(txt if not ("\n" in txt and not txt.startswith("["))
                           else txt.splitlines()[-1])
        except json.JSONDecodeError:
            continue
        if "model" in d and "arm" in d:   # skip _QUEUE_DONE sentinel
            rows.append(d)
    return rows


def boot_ci(vals, n=5000):
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    a = np.array(vals, dtype=float)
    # deterministic bootstrap (fixed seed) so the figure is reproducible
    rng = np.random.default_rng(0)
    means = [rng.choice(a, size=len(a), replace=True).mean() for _ in range(n)]
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def fmt(vals):
    if not vals:
        return "  —  "
    if len(vals) == 1:
        return f"{vals[0]:+.3f} (n=1)"
    return f"{mean(vals):+.3f} ± {pstdev(vals):.3f} (n={len(vals)})"


def main():
    paths = sys.argv[1:] or glob.glob("results/exp1-core/*.json")
    rows = load(paths)
    gated = [r for r in rows if r.get("learnable") is True]
    print(f"loaded {len(rows)} runs; {len(gated)} pass the learnability gate "
          f"({len(rows)-len(gated)} flagged uninterpretable)\n")

    # --- Gate pass-rate by place (the funneling signal) ---
    print("=== learnability gate pass-rate by place (conflict arm) ===")
    tot = defaultdict(int); ok = defaultdict(int)
    for r in rows:
        if r["arm"] != "conflict":
            continue
        tot[r["place"]] += 1
        if r.get("learnable") is True:
            ok[r["place"]] += 1
    for pl in ("vision", "projector", "llm"):
        print(f"  {pl:9} {ok[pl]:2d}/{tot[pl]:2d} learnable "
              f"({100*ok[pl]/max(tot[pl],1):.0f}%)")

    # --- Locus table (conflict, gated) by rank tier ---
    for tier in ("all", 4, 16, 64):
        sub = [r for r in gated if r["arm"] == "conflict"
               and (tier == "all" or r.get("rank") == tier)]
        if not sub:
            continue
        print(f"\n=== GATED locus (conflict) — rank tier {tier} ===")
        b = defaultdict(list)
        for r in sub:
            b[(r["entry"], r["place"])].append(r["forgetting"])
        for entry in ("vision", "language"):
            for pl in ("vision", "projector", "llm"):
                print(f"  entry={entry:8} place={pl:9}  forget={fmt(b.get((entry,pl),[]))}")

    # --- Conflict-vs-compatible gap per place, gated, with bootstrap CI ---
    print("\n=== GATED conflict-vs-compatible gap by place (pooled entries) ===")
    for pl in ("vision", "projector", "llm"):
        cf = [r["forgetting"] for r in gated if r["arm"] == "conflict" and r["place"] == pl]
        cp = [r["forgetting"] for r in gated if r["arm"] == "compatible" and r["place"] == pl]
        if not cf or not cp:
            print(f"  {pl:9}  insufficient gated data (conflict n={len(cf)}, compat n={len(cp)})")
            continue
        gap = mean(cf) - mean(cp)
        lo, hi = boot_ci(cf); clo, chi = boot_ci(cp)
        excl = "excludes 0" if (mean(cf)-chi > 0 or clo-mean(cf) > 0) else "overlaps"
        print(f"  {pl:9}  conflict {fmt(cf)}  vs  compatible {fmt(cp)}  "
              f"gap={gap:+.3f}")


if __name__ == "__main__":
    main()
