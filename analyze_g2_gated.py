"""Gated G2: does A-vs-B LoRA subspace overlap predict forgetting, on
INTERPRETABLE cells only?

The first exp2gen correlation (r=-0.44, n=12) was contaminated: 5/6 conflict
cells were un-learnable (forgetting = failure-to-learn noise). This re-runs the
overlap-vs-forgetting correlation but:
  - keeps ONLY cells with learnable==True (skill A genuinely acquired), and
  - by default restricts to the conflict arm (forgetting is only meaningful
    when there was a real skill to overwrite).

Reuses the validated primitives in analyze_mechanism.py (load_lora_deltas,
overlap_across_modules) — same real A-vs-B principal-angle overlap from the
paired __postA/__postB adapters. Adds the learnability join the original lacked.

Usage:
  python3 analyze_g2_gated.py --ckpt-dir ckpts_g2 --results-dir results_g2 [--arm conflict|all] [--k 8]
"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np

from analyze_mechanism import load_lora_deltas, overlap_across_modules

try:
    from scipy import stats as _st
except ImportError:
    _st = None


def _load(path):
    try:
        t = Path(path).read_text().strip()
        if not t:
            return None
        return json.loads(t.splitlines()[-1] if ("\n" in t and not t.startswith("[")) else t)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="ckpts_g2")
    ap.add_argument("--results-dir", default="results_g2")
    ap.add_argument("--arm", default="conflict", choices=["conflict", "all"])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--isolate-b", action="store_true",
                    help="compare subspace(W_A) vs subspace(W_AB - W_A) = B's "
                         "ISOLATED update (the quantity H5 predicts), instead of "
                         "the cumulative post-B adapter which trivially contains "
                         "W_A. Report BOTH for honesty.")
    args = ap.parse_args()

    # index results by job_id (stem == ckpt dir name by construction)
    res = {}
    for p in glob.glob(f"{args.results_dir}/*.json"):
        if "QUEUE_DONE" in p:
            continue
        d = _load(p)
        if d:
            res[Path(p).stem] = d

    rows = []          # (job_id, overlap, forgetting)
    skipped = {"no_postA": 0, "not_learnable": 0, "no_result": 0, "arm": 0}
    ckroot = Path(args.ckpt_dir)
    for sub in sorted(ckroot.iterdir()) if ckroot.is_dir() else []:
        if not sub.is_dir() or sub.name.endswith("__postA"):
            continue
        job_id = sub.name
        rec = res.get(job_id)
        if rec is None:
            skipped["no_result"] += 1; continue
        if args.arm == "conflict" and rec.get("arm") != "conflict":
            skipped["arm"] += 1; continue
        if rec.get("learnable") is not True:
            skipped["not_learnable"] += 1; continue
        postA = sub.parent / f"{job_id}__postA"
        if not postA.is_dir():
            skipped["no_postA"] += 1; continue
        dA = load_lora_deltas(postA)          # W_A   (post skill-A)
        dAB = load_lora_deltas(sub)           # W_AB  (post A THEN B, same adapter)
        if args.isolate_b:
            # H5 (§4.4) is about the overlap between skill A's update and skill
            # B's update. The saved post-B adapter is CUMULATIVE (W_AB ≈ W_A +
            # ΔB), so overlap(W_A, W_AB) is trivially inflated (W_AB contains
            # W_A) → the flat null we saw. B's ISOLATED update is ΔB = W_AB − W_A
            # (per-module, on the shared modules). Compare subspace(W_A) vs
            # subspace(ΔB) — the actual quantity H5 predicts.
            dB = {m: dAB[m] - dA[m] for m in (set(dA) & set(dAB))}
        else:
            dB = dAB
        per = overlap_across_modules(dA, dB, args.k)
        vals = [v for v in per.values() if not np.isnan(v)]
        if not vals:
            continue
        ov = float(np.mean(vals))
        fg = rec.get("forgetting")
        if fg is None:
            continue
        rows.append((job_id, ov, float(fg)))
        print(f"  {job_id:<55s} overlap={ov:.4f} forget={fg:+.3f}", flush=True)

    print(f"\nskipped: {skipped}")
    print(f"n usable (learnable {args.arm} cells with postA): {len(rows)}")
    if len(rows) < 3:
        print("Not enough gated cells yet to correlate (need >=3). "
              "Re-run as more exp2gen2 checkpoints land.")
        return
    ov = np.array([r[1] for r in rows]); fg = np.array([r[2] for r in rows])
    # manual pearson
    oc, fc = ov - ov.mean(), fg - fg.mean()
    denom = np.sqrt((oc**2).sum() * (fc**2).sum())
    r = float((oc*fc).sum()/denom) if denom else float("nan")
    print(f"\nPearson r={r:+.4f} (n={len(rows)})")
    if _st is not None:
        pr, pp = _st.pearsonr(ov, fg); sr, sp = _st.spearmanr(ov, fg)
        print(f"  scipy Pearson r={pr:+.4f} p={pp:.4g}")
        print(f"  Spearman r={sr:+.4f} p={sp:.4g}")
    print("H2/H5 prediction: overlap POSITIVELY correlated with forgetting.")


if __name__ == "__main__":
    main()
