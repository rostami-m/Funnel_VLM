"""Layer-wise CKA representational-drift analysis (runs on-GPU, like a job).

Loads the base VLM and a conflict-trained copy (base + saved conflict LoRA
adapter), registers forward hooks on each backbone layer, pushes a single fixed
eval batch through both, and computes linear CKA per layer between base and
conflict-trained hidden states. A dip concentrated in the backbone (esp. mid/late
layers) is the representational signature of cross-modal funneling: conflict
training moves the backbone's representations, not the frozen vision pathway.

Reuses vlm_pilot's validated loaders/collate and analyze_mechanism.linear_cka
(the tested primitive). Writes results/<out>.json with per-layer CKA.

Usage (matches the job-runner CLI shape):
  python3 cka_drift.py --model qwen2vl --ckpt ckpts/<conflict_job>/ \
     --entry vision --seed 42 --device cuda --out results/cka__<id>.json --out-single
If --ckpt is omitted it trains a fresh conflict adapter first (self-contained),
so it can run as a standalone job without pre-existing checkpoints.
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import torch

import vis_skills
from vlm_pilot import (MODELS, load_vlm, verify_markers, apply_lora,
                       train_one_epoch, collate_train, RESULTS_DIR)
from analyze_mechanism import linear_cka


def _backbone_layer_names(model, marker: str) -> list[str]:
    """Names of the backbone decoder-layer blocks, in order."""
    seen = {}
    for name, _ in model.named_modules():
        if marker in name:
            tail = name.split(marker, 1)[-1].lstrip(".")
            tok = tail.split(".", 1)[0]
            if tok.isdigit():
                idx = int(tok)
                seen[idx] = f"{marker}.{idx}"
    return [seen[i] for i in sorted(seen)]


def _collect(model, processor, batch, device, marker):
    """Run one fixed batch, capture each backbone decoder-layer BLOCK's output.
    Matches blocks by SUFFIX `{marker}.{i}` so it is robust to PEFT wrapping,
    which prepends `base_model.model.` to every module path (the base and the
    LoRA-wrapped copy therefore have different prefixes but the same suffix).
    Returns {layer_index: (n_tokens, d) ndarray}."""
    import re
    acts = {}
    handles = []
    pat = re.compile(re.escape(marker) + r"\.(\d+)$")  # exact block, not submodule
    for name, m in model.named_modules():
        mm = pat.search(name)
        if not mm:
            continue
        idx = int(mm.group(1))
        def hook(_mod, _inp, out, _i=idx):
            h = out[0] if isinstance(out, (tuple, list)) else out
            acts[_i] = h.detach().float().reshape(-1, h.shape[-1]).cpu().numpy()
        handles.append(m.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        enc = collate_train(batch, processor, device)
        enc.pop("labels", None)
        model(**enc)
    for h in handles:
        h.remove()
    return acts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl", choices=list(MODELS))
    ap.add_argument("--entry", default="vision", choices=["vision", "language"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--n-train", type=int, default=64)
    ap.add_argument("--n-eval", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-sleep", type=float, default=0.0)
    ap.add_argument("--max-cpu-threads", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--out-single", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.max_cpu_threads)
    dev = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu")
    cfg = MODELS[args.model]
    base_skill, conf_skill = vis_skills.PAIR_BY_KEY["CHAIN"]

    # fixed eval batch (skill A, entry E) — identical inputs for both models
    _, ev = vis_skills.train_eval_split(base_skill, args.entry, args.n_train,
                                        args.n_eval, base_seed=args.seed)
    A_tr, _ = vis_skills.train_eval_split(base_skill, args.entry, args.n_train,
                                          args.n_eval, base_seed=args.seed)
    B_tr, _ = vis_skills.train_eval_split(conf_skill, args.entry, args.n_train,
                                          args.n_eval, base_seed=args.seed)

    marker = cfg["llm_marker"]

    # --- Base pass: load, capture, then FREE before building the conflict copy
    # (two full VLMs won't co-reside on a 16GB T4 — that OOM'd the first run). ---
    print(f"[cka] loading base {args.model} on {dev}", flush=True)
    base, processor = load_vlm(cfg, dev)
    verify_markers(base, cfg)
    base_acts = _collect(base, processor, ev, dev, marker)
    print(f"[cka] base captured {len(base_acts)} layers", flush=True)
    del base
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    # --- Conflict pass: fresh copy, train A then B, capture, on the freed GPU ---
    print("[cka] training conflict copy (A then B)…", flush=True)
    conf, processor = load_vlm(cfg, dev)
    if hasattr(conf, "gradient_checkpointing_enable"):
        conf.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(conf, "enable_input_require_grads"):
        conf.enable_input_require_grads()
    conf, _ = apply_lora(conf, cfg, "llm", rank=args.rank, alpha=args.rank * 2)
    for _ in range(args.epochs):
        train_one_epoch(conf, processor, A_tr, dev, args.lr, args.batch_sleep)
    for _ in range(args.epochs):
        train_one_epoch(conf, processor, B_tr, dev, args.lr, args.batch_sleep)
    conf.eval()
    conf_acts = _collect(conf, processor, ev, dev, marker)
    print(f"[cka] conflict captured {len(conf_acts)} layers", flush=True)

    # per-layer CKA (base vs conflict-trained), keyed by layer index
    cka = {}
    for i in sorted(set(base_acts) & set(conf_acts)):
        n = min(base_acts[i].shape[0], conf_acts[i].shape[0])
        cka[i] = linear_cka(base_acts[i][:n], conf_acts[i][:n])
    n_layers = len(base_acts)
    rec = {"model": args.model, "kind": "cka_drift", "entry": args.entry,
           "seed": args.seed, "rank": args.rank, "n_layers": n_layers,
           "cka_per_layer": {str(k): v for k, v in cka.items()},
           "mean_cka": float(sum(cka.values()) / max(len(cka), 1))}
    print(f"[cka] per-layer CKA: {[round(cka[i],3) for i in sorted(cka)]}", flush=True)

    out = Path(args.out) if args.out else RESULTS_DIR / f"cka_{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp"); tmp.write_text(json.dumps(rec)); tmp.replace(out)
    print(f"  saved → {out}", flush=True)


if __name__ == "__main__":
    main()
