"""Clean analysis of the CL-reframe experiments (Tiers 1-3), dedup'd by job_id
(keep the newest file per id), gated where relevant. Prints the three tables
that go into the paper's continual-learning results section.
"""
import json, glob, os, statistics
from collections import defaultdict

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_cl")

def load(pattern):
    """Load newest file per job stem (dedup resume duplicates)."""
    best = {}
    for f in glob.glob(os.path.join(R, pattern)):
        stem = os.path.basename(f).replace(".json", "")
        if stem not in best or os.path.getmtime(f) > os.path.getmtime(best[stem]):
            best[stem] = f
    return [json.load(open(f)) for f in best.values()]

def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return statistics.mean(xs) if xs else float("nan")

# ---------- TIER 1: locus-aware CL (backbone, gated to accA_postA>=0.75) -------
print("="*64)
print("TIER 1 — standard CL methods on the backbone (gated accA_postA>=0.75)")
print("="*64)
t1 = load("clbaseloc__*.json")
bym = defaultdict(list)
for d in t1:
    if d.get("place") == "llm" and d.get("accA_postA", 0) >= 0.75:
        m = d.get("method") or d.get("tier", "").split("_")[0]
        bym[m].append(d)
print(f"  {'method':12} {'forget':>8} {'BWT':>8} {'accB(acq)':>10} n")
for m in sorted(bym, key=lambda k: mean([x['forgetting'] for x in bym[k]])):
    ds = bym[m]
    print(f"  {m:12} {mean([x['forgetting'] for x in ds]):>+8.3f} "
          f"{-mean([x['forgetting'] for x in ds]):>+8.3f} "
          f"{mean([x.get('accB',0) for x in ds]):>10.2f} {len(ds)}")

# ---------- TIER 2: coexistence by locus ------------------------------------
print("\n" + "="*64)
print("TIER 2 — coexistence: one cued adapter holding BOTH skills, by locus")
print("="*64)
t2 = load("coexist__*.json")
byp = defaultdict(list)
for d in t2:
    byp[d["place"]].append(d)
print(f"  {'locus':10} {'A_cued':>7} {'B_cued':>7} {'cued-avg':>9} {'wrong-avg':>10} {'selects?':>9}")
for p in ("vision", "projector", "llm"):
    ds = byp.get(p, [])
    if not ds: continue
    ac, bc = mean([x['acc_A_cued'] for x in ds]), mean([x['acc_B_cued'] for x in ds])
    aw, bw = mean([x['acc_A_wrongcue'] for x in ds]), mean([x['acc_B_wrongcue'] for x in ds])
    cued, wrong = (ac+bc)/2, (aw+bw)/2
    sel = "YES" if cued - wrong > 0.3 else "no"
    print(f"  {p:10} {ac:>7.2f} {bc:>7.2f} {cued:>9.2f} {wrong:>10.2f} {sel:>9}   (n={len(ds)})")

# ---------- TIER 3: 5-task sequence by locus --------------------------------
print("\n" + "="*64)
print("TIER 3 — 5-task conflict sequence, by locus (diag=learn each; BWT/forget)")
print("="*64)
t3 = load("sequence__*.json")
byp = defaultdict(list)
for d in t3:
    byp[d["place"]].append(d)
print(f"  {'locus':10} {'diag(each task learned)':34} {'avg_acc':>8} {'BWT':>8} {'forget':>8}")
for p in ("vision", "projector", "llm"):
    ds = byp.get(p, [])
    if not ds: continue
    K = len(ds[0]['diag'])
    diag = [round(mean([x['diag'][k] for x in ds]), 2) for k in range(K)]
    print(f"  {p:10} {str(diag):34} {mean([x['avg_acc'] for x in ds]):>8.3f} "
          f"{mean([x['bwt'] for x in ds]):>+8.3f} {mean([x['mean_forget'] for x in ds]):>+8.3f}   (n={len(ds)})")
