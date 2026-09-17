#!/usr/bin/env python3
"""R2 — inferential statistics for the repair-transfer claims.

Addresses the reviewer critique that the generalization claim is vote-counting
with no per-cell CIs or significance tests. Computes, over existing transfer
result JSON (schema of transfer_pilot.py):

  * bootstrap 95% CIs for recovery, per (place, arm) group;
  * the causal contrast gap = recovery(backbone,transfer) - recovery(vision,transfer)
    with a seed-paired permutation test;
  * transfer-vs-scrambled permutation test;
  * for a model x dataset sweep: per-cell gap CI + Benjamini-Hochberg across cells.

Pure-Python (no numpy/scipy dependency). Deterministic (fixed RNG).

Usage:
  python3 stats_report.py 'results_disentangle/*.json'
  python3 stats_report.py 'results_mm/exp4mm__*.json' 'results_matrix/runs/**/*.json'
"""
from __future__ import annotations
import glob, json, math, random, sys
from collections import defaultdict
from pathlib import Path

RNG = random.Random(1234)
B = 10000                         # bootstrap / permutation resamples
GATE = 0.80                       # learnability gate on acc_A_learned


def load(patterns):
    rows = []
    for pat in patterns:
        for p in glob.glob(pat, recursive=True):
            if "QUEUE_DONE" in p:
                continue
            try:
                txt = Path(p).read_text().strip()
                r = json.loads(txt) if txt.startswith("{") else None
            except Exception:
                r = None
            if not r:
                # jsonl fallback
                try:
                    for line in Path(p).read_text().splitlines():
                        if line.strip().startswith("{"):
                            j = json.loads(line); j["_srcfile"] = p
                            rows.append(j)
                except Exception:
                    pass
                continue
            r["_srcfile"] = p
            rows.append(r)
    return [r for r in rows if r.get("kind") == "transfer"]


DATASETS = ("fruits", "pets", "food101")


def dataset_of(r):
    """Dataset label: explicit field, else parsed from the source filename."""
    ds = r.get("dataset")
    if ds:
        return ds
    stem = Path(r.get("_srcfile", "")).stem
    for d in DATASETS:
        if d in stem:
            return d
    return r.get("task")


def gated(r) -> bool:
    """Interpretable only if skill A was actually learned (non-NaN, >= gate)."""
    a = r.get("acc_A_learned")
    if a is None or (isinstance(a, float) and math.isnan(a)):
        return False
    return a >= GATE


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def boot_ci(xs, b=B, alpha=0.05):
    if len(xs) < 2:
        return (float("nan"), float("nan"))
    means = []
    n = len(xs)
    for _ in range(b):
        s = [xs[RNG.randrange(n)] for _ in range(n)]
        means.append(sum(s) / n)
    means.sort()
    lo = means[int((alpha / 2) * b)]
    hi = means[int((1 - alpha / 2) * b)]
    return (lo, hi)


def perm_test_paired(a, b, nperm=B):
    """Two-sided paired permutation test on mean(a-b)=0 (sign-flip)."""
    d = [x - y for x, y in zip(a, b)]
    if not d:
        return float("nan"), float("nan")
    obs = mean(d)
    cnt = 0
    n = len(d)
    for _ in range(nperm):
        s = sum((d[i] if RNG.random() < 0.5 else -d[i]) for i in range(n)) / n
        if abs(s) >= abs(obs) - 1e-12:
            cnt += 1
    return obs, (cnt + 1) / (nperm + 1)


def perm_test_unpaired(a, b, nperm=B):
    """Two-sided unpaired permutation test on difference of means."""
    if not a or not b:
        return float("nan"), float("nan")
    obs = mean(a) - mean(b)
    pool = a + b
    na = len(a)
    cnt = 0
    for _ in range(nperm):
        RNG.shuffle(pool)
        s = mean(pool[:na]) - mean(pool[na:])
        if abs(s) >= abs(obs) - 1e-12:
            cnt += 1
    return obs, (cnt + 1) / (nperm + 1)


def bh(pvals, q=0.05):
    """Benjamini-Hochberg; returns set of indices rejected at FDR q."""
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    rej, kmax = set(), -1
    for rank, i in enumerate(idx, 1):
        if pvals[i] <= q * rank / m:
            kmax = rank
    for rank, i in enumerate(idx, 1):
        if rank <= kmax:
            rej.add(i)
    return rej


def by_seed(rows, place, arm):
    return {r["seed"]: r["recovery"] for r in rows
            if r.get("place") == place and r.get("repair_arm") == arm
            and r.get("recovery") is not None}


def report_group(rows, title):
    print(f"\n{'='*70}\n{title}   (gated n={len(rows)})\n{'='*70}")
    # per (place, arm) CIs
    grp = defaultdict(list)
    for r in rows:
        if r.get("recovery") is not None:
            grp[(r.get("place"), r.get("repair_arm"))].append(r["recovery"])
    print(f"{'place':12}{'arm':11}{'n':>3}  {'mean':>8}   95% CI")
    for (pl, arm), xs in sorted(grp.items(), key=lambda kv: str(kv[0])):
        lo, hi = boot_ci(xs)
        ci = f"[{lo:+.3f}, {hi:+.3f}]" if not math.isnan(lo) else "  (n<2) "
        print(f"{str(pl):12}{str(arm):11}{len(xs):>3}  {mean(xs):+8.3f}   {ci}")

    # causal contrast: backbone-transfer vs vision-transfer (seed-paired)
    bt = by_seed(rows, "llm", "transfer")
    vt = by_seed(rows, "vision", "transfer")
    shared = sorted(set(bt) & set(vt))
    if shared:
        a = [bt[s] for s in shared]
        b = [vt[s] for s in shared]
        obs, p = perm_test_paired(a, b)
        lo, hi = boot_ci([x - y for x, y in zip(a, b)])
        print(f"\n  CAUSAL CONTRAST gap = backbone_transfer - vision_transfer "
              f"(paired, n={len(shared)} seeds)")
        print(f"    gap = {obs:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  perm p = {p:.4f}")
    # transfer vs scrambled (backbone)
    tb = by_seed(rows, "llm", "transfer")
    sb = by_seed(rows, "llm", "scrambled")
    sh2 = sorted(set(tb) & set(sb))
    if sh2:
        a = [tb[s] for s in sh2]; b = [sb[s] for s in sh2]
        obs, p = perm_test_paired(a, b)
        print(f"  SPECIFICITY  backbone transfer - scrambled "
              f"(paired, n={len(sh2)}): {obs:+.3f}  perm p = {p:.4f}")


def report_sweep(rows):
    """Per model x dataset gap with BH correction (matrix sweep)."""
    cells = defaultdict(lambda: defaultdict(dict))  # (model,ds)->(place,arm)->{seed:rec}
    for r in rows:
        ds = dataset_of(r)
        if r.get("recovery") is None:
            continue
        cells[(r.get("model"), ds)][(r.get("place"), r.get("repair_arm"))][r.get("seed")] = \
            r.get("recovery")
    print(f"\n{'='*70}\nMODEL x DATASET SWEEP — per-cell gap + BH FDR\n{'='*70}")
    labels, gaps, pvals, cis = [], [], [], []
    pooled_a, pooled_b = [], []
    for (model, ds), pa in sorted(cells.items(), key=lambda kv: str(kv[0])):
        bt = pa.get(("llm", "transfer"), {})
        vt = pa.get(("vision", "transfer"), {})
        shared = sorted(set(bt) & set(vt))
        if len(shared) < 2:
            continue
        a = [bt[s] for s in shared]; b = [vt[s] for s in shared]
        pooled_a += a; pooled_b += b
        obs, p = perm_test_paired(a, b)
        lo, hi = boot_ci([x - y for x, y in zip(a, b)])
        labels.append(f"{model}/{ds}"); gaps.append(obs); pvals.append(p)
        cis.append((lo, hi))
    if not labels:
        print("  (no cells with both loci and >=2 shared seeds found)")
        return
    rej = bh(pvals)
    print(f"{'cell':28}{'gap':>8}   {'95% CI':>20}   {'p':>7}  sig(FDR.05)")
    npos = 0
    for i, lab in enumerate(labels):
        lo, hi = cis[i]
        star = "***" if i in rej else ""
        if lo > 0:
            npos += 1
        print(f"{lab:28}{gaps[i]:+8.3f}   [{lo:+.3f}, {hi:+.3f}]   {pvals[i]:.4f}  {star}")
    print(f"\n  cells with gap CI strictly > 0 : {npos}/{len(labels)}")
    print(f"  cells significant at FDR 0.05  : {len(rej)}/{len(labels)}")
    print("  (replaces the 'positive in direction in 12/14' vote-count.)")
    # Pooled cross-cell test — properly powered (per-cell n=5 sign-flip bottoms
    # out at p=0.0625, so significance must be assessed pooled across cells).
    if pooled_a:
        obs, p = perm_test_paired(pooled_a, pooled_b)
        lo, hi = boot_ci([x - y for x, y in zip(pooled_a, pooled_b)])
        print(f"\n  POOLED across all cells (n={len(pooled_a)} seed-paired diffs):")
        print(f"    mean gap = {obs:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  perm p = {p:.5f}")
        print("    (per-cell n=5 cannot reach p<0.05 alone; the pooled test is the "
              "powered claim.)")


def main():
    patterns = sys.argv[1:] or ["results_disentangle/*.json"]
    rows = load(patterns)
    print(f"loaded {len(rows)} transfer rows from {patterns}")
    grows = [r for r in rows if gated(r)]
    print(f"gated (acc_A_learned >= {GATE}): {len(grows)}")

    # split synthetic/ecological single-model contrast vs multi-model sweep
    single = [r for r in grows if (r.get("task") in ("signal", "chain", "realvqa"))
              and r.get("dataset") in (None, "")]
    if single:
        report_group(single, "SINGLE-SETTING CAUSAL CONTRAST")
    report_sweep(grows)


if __name__ == "__main__":
    main()
