"""Experiment 2 — mechanism analysis for cross-modal conflict repair.

The H2 hypothesis ("cross-modal funneling") is that a conflict between two
skills is resolved inside the LLM backbone regardless of the *entry* modality
that carried the conflicting information. If that is true, then the LoRA update
directions that skill A carves out and the ones skill B carves out should
*overlap* in weight space — and the more they overlap, the more B's update
overwrites A, i.e. the more catastrophic forgetting we observe. That is the
bridge from H2 to the classical unimodal-continual-learning story: forgetting
is driven by shared low-rank update subspaces.

This script provides three analyses, each independently runnable via --analysis:

  overlap  — THE KEY ANALYSIS. Per-module Grassmann/principal-angle overlap
             between skill-A's update subspace and skill-B's, from the saved
             conflict-arm LoRA checkpoints. (Blocked on an upstream change; see
             the big TODO in subspace_overlap_analysis.)
  cka      — linear CKA of hidden activations, base vs conflict-trained model.
             `linear_cka` is implemented correctly; activation collection is a
             clearly-marked stub (needs the real models + a fixed eval batch).
  corr     — join per-checkpoint overlap scores with the `forgetting` field of
             the result JSONs and test whether overlap predicts forgetting
             (Pearson + Spearman). This is the H2 -> unimodal-CL bridge test.

Checkpoints are produced by exp1 runs (see experiments.py) with --save-ckpt:
conflict-arm, MED tier, seeds 42-44 only. Each ckpt dir holds PEFT adapter
files (adapter_model.safetensors, adapter_config.json) written by
model.save_pretrained() in vlm_pilot.py. Job ids follow experiments.py:
    exp1__qwen2vl__{entry}__{place}__{arm}__s{seed}__r{rank}__{tier}

Standard scientific-Python only: torch, numpy, safetensors, json, argparse,
pathlib, glob; scipy.stats is used if present, otherwise Pearson is computed
by hand and Spearman is skipped with a note.
"""

from __future__ import annotations
import argparse
import glob
import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import torch

try:
    from scipy import stats as _scipy_stats
except ImportError:                       # scipy is optional; degrade gracefully
    _scipy_stats = None


# ---------------------------------------------------------------------------
# LoRA delta reconstruction
# ---------------------------------------------------------------------------
# PEFT stores, per target module, two tensors in adapter_model.safetensors:
#     ...<module>.lora_A.weight   shape (r, in_features)
#     ...<module>.lora_B.weight   shape (out_features, r)
# The effective weight update injected at that module is
#     delta_W = (lora_alpha / r) * (B @ A)            shape (out, in)
# so B @ A has rank <= r. The row space / column space of delta_W *is* the
# low-rank subspace the adapter learned; that is what we compare across skills.

# Regex to strip the PEFT key down to a bare module name and its A/B role.
# Real keys look like:
#   base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight
_LORA_KEY = re.compile(r"^(?P<module>.+?)\.lora_(?P<role>[AB])\.(?:weight|default\.weight)$")


def _read_safetensors(ckpt_dir: Path) -> dict[str, torch.Tensor]:
    """Load the adapter tensors from a PEFT checkpoint dir as CPU float32.

    Prefers the `safetensors` library; falls back to torch's .bin if a legacy
    adapter_model.bin is present instead.
    """
    st_path = ckpt_dir / "adapter_model.safetensors"
    if st_path.exists():
        # Local import so the rest of the module works even without safetensors.
        from safetensors.torch import load_file
        raw = load_file(str(st_path), device="cpu")
    else:
        bin_path = ckpt_dir / "adapter_model.bin"
        if not bin_path.exists():
            raise FileNotFoundError(
                f"no adapter_model.safetensors or .bin in {ckpt_dir}")
        raw = torch.load(str(bin_path), map_location="cpu")
    return {k: v.to(torch.float32) for k, v in raw.items()}


def _lora_scaling(ckpt_dir: Path) -> float:
    """Return alpha / r for this adapter, read from adapter_config.json.

    This is exactly the scale PEFT applies to B @ A at inference, so folding it
    into delta_W keeps our subspaces on the same footing as the deployed model.
    (For pure *subspace* comparison the scalar cancels in the principal angles,
    but we keep it so delta_W is physically the real update.)
    """
    cfg_path = ckpt_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text())
    r = cfg.get("r", 1)
    alpha = cfg.get("lora_alpha", r)
    return float(alpha) / float(r) if r else 1.0


def load_lora_deltas(ckpt_dir: str | Path) -> dict[str, torch.Tensor]:
    """Reconstruct {module_name -> delta_W} from a saved PEFT LoRA checkpoint.

    Pairs lora_A with lora_B by module name and returns the scaled effective
    update delta_W = (alpha/r) * B @ A for every module that has both halves.
    Tensors are CPU float32, shape (out_features, in_features).
    """
    ckpt_dir = Path(ckpt_dir)
    tensors = _read_safetensors(ckpt_dir)
    scale = _lora_scaling(ckpt_dir)

    # Bucket A/B tensors by their shared module name.
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in tensors.items():
        m = _LORA_KEY.match(key)
        if not m:
            continue  # skip non-LoRA entries (e.g. embeddings, biases)
        pairs.setdefault(m.group("module"), {})[m.group("role")] = tensor

    deltas: dict[str, torch.Tensor] = {}
    for module, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            continue  # a lone half is unusable; skip and let the caller notice
        A, B = ab["A"], ab["B"]          # A:(r,in)  B:(out,r)
        deltas[module] = scale * (B @ A)  # -> (out, in)
    return deltas


# ---------------------------------------------------------------------------
# Subspace-overlap primitive (Grassmann / principal angles)
# ---------------------------------------------------------------------------

def subspace_overlap(dW_A: torch.Tensor, dW_B: torch.Tensor, k: int) -> float:
    """Normalized subspace overlap in [0, 1] between two update matrices.

    We take the top-k left singular vectors of each delta_W (its dominant
    column/output subspace), then measure how aligned those two k-dim subspaces
    are via principal angles. If U_A, U_B are the orthonormal bases, the singular
    values of U_A^T U_B are exactly cos(theta_i) for the principal angles theta_i.
    The overlap score is mean(cos^2(theta_i)):

        1.0  -> the subspaces coincide  (B's update lives where A's did)
        0.0  -> the subspaces are orthogonal (no shared directions)

    mean(cos^2) equals the "projection" metric ||U_A^T U_B||_F^2 / k, a standard
    Grassmann similarity that is symmetric and basis-independent.
    """
    # Effective rank is bounded by the LoRA rank and the matrix dimensions.
    k_eff = int(min(k, dW_A.shape[0], dW_A.shape[1], dW_B.shape[0], dW_B.shape[1]))
    if k_eff < 1:
        return float("nan")

    # SVD (full_matrices=False gives economy-size U). We only need the left
    # vectors U (output-space directions). Work in float32 for a stable SVD.
    U_A = torch.linalg.svd(dW_A.to(torch.float32), full_matrices=False).U[:, :k_eff]
    U_B = torch.linalg.svd(dW_B.to(torch.float32), full_matrices=False).U[:, :k_eff]

    # Principal-angle cosines are the singular values of U_A^T U_B.
    cos_theta = torch.linalg.svdvals(U_A.T @ U_B)  # length k_eff, in [0, 1]
    return float(torch.mean(cos_theta.pow(2)).item())


def overlap_across_modules(deltas_A: dict[str, torch.Tensor],
                           deltas_B: dict[str, torch.Tensor],
                           k: int) -> dict[str, float]:
    """Per-module subspace overlap for every module present in BOTH adapters."""
    common = sorted(set(deltas_A) & set(deltas_B))
    return {m: subspace_overlap(deltas_A[m], deltas_B[m], k) for m in common}


# ---------------------------------------------------------------------------
# Analysis 1 — subspace overlap
# ---------------------------------------------------------------------------

def subspace_overlap_analysis(ckpt_dirs: list[Path], k_cap: int = 8) -> dict[str, float]:
    """Compute a mean subspace-overlap score per conflict checkpoint.

    Returns {job_id -> mean_overlap} for use by the correlation analysis.

    TODO (REQUIRED upstream change in vlm_pilot.py):
        A *proper* A-vs-B subspace comparison needs BOTH of the following
        adapters for the same run:
          (1) the adapter state right after Phase 1 (skill A only)  -> delta_W_A
          (2) the adapter state right after Phase 2 (skill A then B) -> current
        Today vlm_pilot.py only calls model.save_pretrained() ONCE, after Phase 2
        (the `--save-ckpt` branch near the end of main()). So on disk we have only
        the post-B adapter. vlm_pilot.py should additionally save an intermediate
        checkpoint after Phase 1, e.g. accept `--save-ckpt-A <dir>` and call
        model.save_pretrained(dir) right after the Phase-1 loop (before Phase 2
        overwrites the weights). Then this function can load both and call
        overlap_across_modules(deltas_A, deltas_B, k).

        Interim (single-checkpoint) semantics implemented below:
          - delta_W_A := the isolated skill-A update  (NOT available yet)
          - delta_W_B := the *post-B* update we do have
        With only the post-B adapter, the meaningful skill-A subspace is missing,
        so we CANNOT compute a real A-vs-B overlap. To keep the pipeline runnable
        and honest, we report, per checkpoint, the internal *self-consistency* of
        the recovered subspace as a placeholder diagnostic (overlap of a matrix
        with itself == 1.0 by construction), and loudly flag it as a placeholder.
        Do NOT use these numbers scientifically until (1) lands; they exist only
        so `--analysis corr` has a wired-up input to exercise end to end.
    """
    scores: dict[str, float] = {}
    for ckpt_dir in ckpt_dirs:
        job_id = ckpt_dir.name
        # Look for the (future) post-A adapter alongside the post-B one.
        post_A_dir = ckpt_dir.parent / f"{job_id}__postA"
        deltas_B = load_lora_deltas(ckpt_dir)

        if post_A_dir.is_dir():
            # The real analysis, once vlm_pilot.py saves the post-A adapter.
            deltas_A = load_lora_deltas(post_A_dir)
            per_mod = overlap_across_modules(deltas_A, deltas_B, k_cap)
            mode = "A-vs-B"
        else:
            # Placeholder: post-A adapter missing (see TODO above). Self-overlap
            # is trivially ~1.0 and is NOT a scientific result — flagged below.
            per_mod = overlap_across_modules(deltas_B, deltas_B, k_cap)
            mode = "PLACEHOLDER(self)"

        vals = [v for v in per_mod.values() if not np.isnan(v)]
        mean_overlap = float(np.mean(vals)) if vals else float("nan")
        scores[job_id] = mean_overlap
        print(f"  {job_id}: mean_overlap={mean_overlap:.4f}  "
              f"[{mode}, {len(per_mod)} modules, k<= {k_cap}]", flush=True)
        if mode.startswith("PLACEHOLDER"):
            print("    ^ PLACEHOLDER: post-A adapter not found; this is a "
                  "self-overlap diagnostic, not a real A-vs-B measurement.",
                  flush=True)
    return scores


# ---------------------------------------------------------------------------
# Analysis 2 — CKA representational drift
# ---------------------------------------------------------------------------

def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear Centered Kernel Alignment between two activation matrices.

    X, Y are (n_samples, d_x) and (n_samples, d_y) — the SAME n samples pushed
    through a layer in two models (e.g. base vs conflict-trained). CKA is
    invariant to orthogonal transforms and isotropic scaling, so it measures
    how similarly a layer *represents* the eval batch across the two models;
    a drop signals representational drift induced by conflict training.

    Linear-kernel HSIC form (Kornblith et al., 2019):
        CKA(X, Y) = ||Y^T X||_F^2 / ( ||X^T X||_F * ||Y^T Y||_F )
    after centering the columns (features) of X and Y. Returns a scalar in
    [0, 1]; 1.0 means identical representations up to rotation/scale.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"row (sample) counts must match: {X.shape} vs {Y.shape}")

    # Center features across the sample axis (required for the HSIC identity).
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)

    # ||Y^T X||_F^2 is the linear-kernel HSIC numerator; the denominators are the
    # self-HSIC normalizers. Using the d x d cross-gram (Y^T X) avoids forming
    # the n x n kernel. np.dot() (rather than the @ operator) sidesteps a NumPy
    # BLAS-dispatch quirk that emits spurious over/underflow RuntimeWarnings on
    # some builds even for well-scaled finite inputs.
    hsic_xy = np.linalg.norm(np.dot(Y.T, X), ord="fro") ** 2
    norm_x = np.linalg.norm(np.dot(X.T, X), ord="fro")
    norm_y = np.linalg.norm(np.dot(Y.T, Y), ord="fro")
    denom = norm_x * norm_y
    if denom == 0.0:
        return float("nan")
    return float(hsic_xy / denom)


def cka_drift_analysis(ckpt_dir: Optional[Path] = None,
                       eval_batch=None,
                       device: str = "cpu") -> dict[str, float]:
    """STUB: layer-wise CKA drift, base model vs conflict-trained model.

    Structure of the real analysis (NOT yet implemented — needs live models):

      1. Load the base VLM (vlm_pilot.load_vlm) and a *copy* with the conflict
         LoRA adapter merged/attached (PeftModel.from_pretrained(base, ckpt_dir)).
      2. Register forward hooks on each `model.language_model.layers.<i>` block
         (the LLM backbone — where H2 says conflict is resolved) in BOTH models.
         Each hook stashes the block's output hidden states.
      3. Run a SINGLE fixed eval batch through both models (no grad, eval mode,
         identical inputs — reuse vlm_pilot.collate / an eval split so token
         alignment is guaranteed). Flatten each layer's activations to
         (n_tokens, d_model); the row count n must match between the two models.
      4. For each layer i, cka[i] = linear_cka(X_base_i, X_conflict_i).

    A per-layer CKA curve that dips in mid/late LLM layers — and dips more for
    higher-forgetting cells — is the representational signature predicted by H2.

    We intentionally do NOT fabricate activations here: `linear_cka` above is the
    real, tested primitive; wiring the hooks/models is deferred so this stub never
    returns fake science. Called with no live models it explains the requirement
    and returns an empty dict.
    """
    print("[cka] STUB — representational-drift analysis is not wired to live "
          "models yet.")
    print("      Needs: base VLM + conflict-adapter model, forward hooks on each "
          "language_model.layers.<i>, a fixed eval batch, then linear_cka() "
          "per layer (that primitive IS implemented and tested).")
    if ckpt_dir is not None:
        print(f"      (requested for ckpt: {ckpt_dir})")
    return {}


# ---------------------------------------------------------------------------
# Analysis 3 — forgetting vs overlap correlation (the H2 -> CL bridge)
# ---------------------------------------------------------------------------

def _pearson(x: np.ndarray, y: np.ndarray) -> tuple[float, Optional[float]]:
    """Pearson r; p-value only if scipy is available (needs a t/beta CDF)."""
    if _scipy_stats is not None:
        r, p = _scipy_stats.pearsonr(x, y)
        return float(r), float(p)
    # Manual Pearson correlation coefficient; p-value left as None w/o scipy.
    xc, yc = x - x.mean(), y - y.mean()
    denom = np.sqrt((xc ** 2).sum() * (yc ** 2).sum())
    r = float((xc * yc).sum() / denom) if denom else float("nan")
    return r, None


def _load_result(path: Path) -> Optional[dict]:
    """Read one result JSON, tolerating the jsonl fallback (last object wins)."""
    try:
        text = path.read_text().strip()
        if not text:
            return None
        # --out-single writes one object; the jsonl fallback appends many.
        if "\n" in text and not text.startswith("["):
            text = text.splitlines()[-1]
        return json.loads(text)
    except (json.JSONDecodeError, OSError):
        return None


def forgetting_vs_overlap_correlation(results_glob: str,
                                      overlaps: dict[str, float]) -> Optional[dict]:
    """Correlate per-checkpoint subspace overlap with observed forgetting.

    H2 -> unimodal-CL prediction: higher A/B update-subspace overlap should
    predict MORE forgetting (positive correlation). We join `overlaps`
    (job_id -> overlap) to the `forgetting` field of results/<job_id>.json,
    print a small table, and report Pearson (+ Spearman if scipy is present)
    with p-values.
    """
    # Index result files by job id (the filename stem == job_id by construction).
    result_by_id: dict[str, dict] = {}
    for path_str in glob.glob(results_glob):
        path = Path(path_str)
        rec = _load_result(path)
        if rec is not None:
            result_by_id[path.stem] = rec

    # Inner join on job_id; keep only rows with a numeric forgetting + overlap.
    rows: list[tuple[str, float, float]] = []
    for job_id, overlap in overlaps.items():
        rec = result_by_id.get(job_id)
        if rec is None:
            continue
        forget = rec.get("forgetting")
        if forget is None or overlap is None or np.isnan(overlap):
            continue
        rows.append((job_id, float(overlap), float(forget)))

    if len(rows) < 2:
        print(f"[corr] only {len(rows)} joined (overlap, forgetting) pair(s); "
              "need >= 2 to correlate. (Overlaps come from --analysis overlap; "
              "forgetting from results/<job_id>.json.)")
        return None

    print("\n  job_id                                              overlap  forgetting")
    print("  " + "-" * 74)
    for job_id, ov, fg in sorted(rows, key=lambda r: r[0]):
        print(f"  {job_id:<50s}  {ov:7.4f}  {fg:+8.4f}")

    ov_arr = np.array([r[1] for r in rows], dtype=np.float64)
    fg_arr = np.array([r[2] for r in rows], dtype=np.float64)

    pear_r, pear_p = _pearson(ov_arr, fg_arr)
    out: dict = {"n": len(rows), "pearson_r": pear_r, "pearson_p": pear_p}
    p_str = f"p={pear_p:.4g}" if pear_p is not None else "p=n/a (install scipy)"
    print(f"\n  Pearson:  r={pear_r:+.4f}  {p_str}  (n={len(rows)})")

    if _scipy_stats is not None:
        sp_r, sp_p = _scipy_stats.spearmanr(ov_arr, fg_arr)
        out["spearman_r"], out["spearman_p"] = float(sp_r), float(sp_p)
        print(f"  Spearman: r={sp_r:+.4f}  p={sp_p:.4g}  (n={len(rows)})")
    else:
        print("  Spearman: skipped — requires scipy (pip install scipy).")

    print("  H2 prediction: overlap should be POSITIVELY correlated with "
          "forgetting.")
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _find_ckpt_dirs(ckpt_root: Path) -> list[Path]:
    """Return checkpoint subdirs that look like real PEFT adapters.

    A valid dir contains adapter_config.json (post-A helper dirs are excluded so
    we iterate one row per run, not the post-A halves themselves).
    """
    if not ckpt_root.is_dir():
        return []
    dirs = []
    for sub in sorted(ckpt_root.iterdir()):
        if not sub.is_dir() or sub.name.endswith("__postA"):
            continue
        if (sub / "adapter_config.json").exists():
            dirs.append(sub)
    return dirs


def main():
    ap = argparse.ArgumentParser(
        description="Experiment 2 mechanism analysis (subspace overlap / CKA / "
                    "overlap-vs-forgetting correlation).")
    ap.add_argument("--results-dir", default="results",
                    help="dir of per-job result JSONs (default: results)")
    ap.add_argument("--ckpt-dir", default="ckpts",
                    help="dir of saved PEFT adapter checkpoints (default: ckpts)")
    ap.add_argument("--analysis", default="all",
                    choices=["overlap", "cka", "corr", "all"],
                    help="which analysis to run (default: all)")
    ap.add_argument("--k", type=int, default=8,
                    help="cap on singular vectors per module for overlap "
                         "(effective k = min(rank, dims, --k))")
    args = ap.parse_args()

    ckpt_root = Path(args.ckpt_dir)
    results_dir = Path(args.results_dir)

    ckpt_dirs = _find_ckpt_dirs(ckpt_root)
    want_ckpts = args.analysis in ("overlap", "corr", "cka", "all")

    if want_ckpts and not ckpt_dirs:
        # Be defensive: no checkpoints yet is the EXPECTED early state, not an
        # error. Explain how they get produced and exit cleanly.
        print(f"[analyze_mechanism] no LoRA checkpoints found under "
              f"{ckpt_root}/ .")
        print("These are produced by exp1 runs launched with --save-ckpt "
              "(conflict arm, MED tier, seeds 42-44; see experiments.py). "
              "Each ckpt dir holds adapter_model.safetensors + "
              "adapter_config.json.")
        print("Nothing to analyze yet — exiting cleanly.")
        return 0

    overlaps: dict[str, float] = {}

    if args.analysis in ("overlap", "all"):
        print(f"\n=== subspace overlap ({len(ckpt_dirs)} checkpoint(s)) ===")
        overlaps = subspace_overlap_analysis(ckpt_dirs, k_cap=args.k)

    if args.analysis in ("cka", "all"):
        print("\n=== CKA representational drift ===")
        # Stub call per checkpoint so the intended per-run structure is visible.
        for ckpt_dir in ckpt_dirs:
            cka_drift_analysis(ckpt_dir=ckpt_dir)

    if args.analysis in ("corr", "all"):
        print("\n=== forgetting vs overlap correlation ===")
        if not overlaps:
            # 'corr' run standalone: recompute overlaps so we have a join key.
            overlaps = subspace_overlap_analysis(ckpt_dirs, k_cap=args.k)
        forgetting_vs_overlap_correlation(
            str(results_dir / "*.json"), overlaps)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
