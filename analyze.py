"""Aggregate pilot results and print G0 verdict.

Reports end-of-training forgetting AND peak forgetting (worst acc_A mid B-training),
since the nonce design may show transient forgetting that partially recovers.
"""
import json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


def load(paths):
    rows = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def agg(rows, keys, val="forgetting"):
    b = defaultdict(list)
    for r in rows:
        if val in r:
            b[tuple(r[k] for k in keys)].append(r[val])
    return b


def fmt(vals):
    if not vals:        return "—"
    if len(vals) == 1:  return f"{vals[0]:+.3f}  (n=1)"
    return f"{mean(vals):+.3f} ± {pstdev(vals):.3f}  (n={len(vals)})"


def main():
    paths = sys.argv[1:] or list(Path("results").glob("*.jsonl"))
    if not paths:
        sys.exit("no results files — run vlm_pilot.py first")
    rows = load(paths)
    print(f"loaded {len(rows)} runs\n")

    for model in sorted({r["model"] for r in rows}):
        mr = [r for r in rows if r["model"] == model]
        print(f"{'='*16} {model} {'='*16}")

        print("\n[Q1] conflict vs compatible  "
              "(end-of-training forgetting; want conflict>0, compatible≈0)")
        b = agg(mr, ["arm", "entry", "place", "pair"])
        for key in sorted(b):
            arm, entry, place, pair = key
            pk = agg(mr, ["arm", "entry", "place", "pair"], val="peak_forgetting")
            print(f"  {pair:5} {arm:11} entry={entry:8} place={place:9}  "
                  f"forget={fmt(b[key])}  peak={fmt(pk.get(key,[]))}")

        print("\n[acquired]  (learning B; forgetting only meaningful when high)")
        ba = agg(mr, ["arm", "entry", "place", "pair"], val="acquired")
        for key in sorted(ba):
            arm, entry, place, pair = key
            print(f"  {pair:5} {arm:11} entry={entry:8} place={place:9}  "
                  f"acquired={fmt(ba[key])}")

        print("\n[Q2] locus (conflict arm: which module forgets most?)")
        bl = agg([r for r in mr if r["arm"] == "conflict"],
                 ["entry", "pair", "place"])
        for key in sorted(bl):
            entry, pair, place = key
            pk = agg([r for r in mr if r["arm"]=="conflict"],
                     ["entry", "pair", "place"], val="peak_forgetting")
            print(f"  entry={entry:8} {pair:5} place={place:9}  "
                  f"forget={fmt(bl[key])}  peak={fmt(pk.get(key,[]))}")

        print("\n[Q3] entry modality shift (conflict arm, across placements)")
        be = agg([r for r in mr if r["arm"] == "conflict"], ["entry", "pair"])
        for key in sorted(be):
            entry, pair = key
            print(f"  entry={entry:8} {pair:5}  forget={fmt(be[key])}")
        print()

    # G0 verdict
    conflict_rows = [r for r in rows if r["arm"] == "conflict"]
    compat_rows   = [r for r in rows if r["arm"] == "compatible"]
    if conflict_rows:
        cf  = mean(r["forgetting"] for r in conflict_rows)
        cpf = mean(r.get("peak_forgetting", r["forgetting"]) for r in conflict_rows)
        co  = mean(r["forgetting"] for r in compat_rows) if compat_rows else float("nan")
        print(f"G0 CHECK")
        print(f"  conflict end-forget={cf:+.3f}  peak-forget={cpf:+.3f}  "
              f"compatible={co:+.3f}")
        g0a = cpf > 0.20
        print(f"  (a) peak conflict > 20pp?   {'PASS ✓' if g0a else 'FAIL — need stronger conflict'}")
        entries = {r["entry"] for r in conflict_rows}
        if len(entries) > 1:
            by_e = defaultdict(list)
            for r in conflict_rows:
                by_e[r["entry"]].append(r.get("peak_forgetting", r["forgetting"]))
            vf = mean(by_e.get("vision",   [0]))
            lf = mean(by_e.get("language", [0]))
            g0b = abs(vf - lf) > 0.05
            print(f"  (b) vision={vf:+.3f}  language={lf:+.3f}  "
                  f"entry-difference>5pp?  {'PASS ✓' if g0b else 'not yet — collect more'}")
        else:
            print(f"  (b) only one entry modality so far")


if __name__ == "__main__":
    main()
