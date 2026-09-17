"""Activation patching (causal tracing) for the conflict construct.

Standard mech-interp causal localization, adapted to our VLM setup following the
methodology reviewers expect (Palit et al. 2023 for VLMs; Meng et al. ROME for
the metric/corruption discipline). We run a CLEAN input (answer y_clean) and a
CORRUPTED input (same structure, different discriminating attribute → answer
y_corr). We then, one backbone layer at a time, PATCH the clean layer's
last-prompt-token hidden state into the corrupted forward pass, and measure how
much the answer logit-difference d = logit(y_clean) - logit(y_corr) is restored
toward the clean value. The layer with the largest restoration is where the
answer is causally determined.

We report per-layer restoration (normalized to [0,1]: 0 = corrupted baseline,
1 = fully clean), averaged over paired items, in the conflict-trained model.
Metric = logit difference (the recommended exploratory metric). We patch the
CLEAN→CORRUPTED direction (denoising), the standard causal-tracing direction.

Reuses vlm_pilot loaders/collate. Writes per-layer restoration.

Usage: python3 act_patch.py --model qwen2vl --entry vision --seed 42 \
   --device cuda --out results/actpatch__...json --out-single
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import torch

import vis_skills
from vlm_pilot import (MODELS, load_vlm, verify_markers, apply_lora,
                       train_one_epoch, collate_train, RESULTS_DIR)


def _layer_modules(model, marker):
    pat = re.compile(re.escape(marker) + r"\.(\d+)$")
    out = {}
    for name, m in model.named_modules():
        mm = pat.search(name)
        if mm:
            out[int(mm.group(1))] = m
    return out


def _last_logits(model, enc):
    with torch.no_grad():
        return model(**enc).logits[:, -1, :].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl", choices=list(MODELS))
    ap.add_argument("--entry", default="vision", choices=["vision", "language"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--n-train", type=int, default=64)
    ap.add_argument("--n-pairs", type=int, default=16)
    ap.add_argument("--n-eval", type=int, default=64)  # accepted+ignored: eval size comes from --n-pairs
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
    marker = cfg["llm_marker"]
    tok_id = None
    base_skill, conf_skill = vis_skills.PAIR_BY_KEY["CHAIN"]
    A_tr, A_ev = vis_skills.train_eval_split(base_skill, args.entry, args.n_train,
                                             args.n_pairs * 2, base_seed=args.seed)
    B_tr, _ = vis_skills.train_eval_split(conf_skill, args.entry, args.n_train,
                                          args.n_pairs, base_seed=args.seed)

    model, processor = load_vlm(cfg, dev)
    verify_markers(model, cfg)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model, _ = apply_lora(model, cfg, "llm", rank=args.rank, alpha=args.rank * 2)
    for _ in range(args.epochs):
        train_one_epoch(model, processor, A_tr, dev, args.lr, args.batch_sleep)
    for _ in range(args.epochs):
        train_one_epoch(model, processor, B_tr, dev, args.lr, args.batch_sleep)
    model.eval()
    tok = processor.tokenizer
    layers = _layer_modules(model, marker)

    def ans_id(item):
        ids = tok(" " + item["answer"], add_special_tokens=False)["input_ids"]
        return ids[0] if ids else None

    # form clean/corrupted PAIRS from skill-A eval items with DIFFERENT answers
    ev = [it for it in A_ev if ans_id(it) is not None]
    pairs = []
    for i in range(0, len(ev) - 1, 2):
        a, b = ev[i], ev[i + 1]
        if ans_id(a) != ans_id(b):
            pairs.append((a, b))
        if len(pairs) >= args.n_pairs:
            break

    # captured clean hidden states (last prompt token) per layer, per pair
    restore = {i: [] for i in layers}
    for clean, corr in pairs:
        yc, yr = ans_id(clean), ans_id(corr)
        enc_clean = collate_train([clean], processor, dev); enc_clean.pop("labels", None)
        enc_corr  = collate_train([corr],  processor, dev); enc_corr.pop("labels", None)
        # capture clean last-token states
        clean_h = {}
        hs = []
        for i, m in layers.items():
            def cap(_mod,_inp,out,_i=i):
                h=out[0] if isinstance(out,(tuple,list)) else out
                clean_h[_i]=h[:, -1, :].detach().clone()
            hs.append(m.register_forward_hook(cap))
        _last_logits(model, enc_clean)
        for h in hs: h.remove()
        # baseline corrupted + clean logit-diffs
        lc = _last_logits(model, enc_corr); d_corr = (lc[0,yc]-lc[0,yr]).item()
        lk = _last_logits(model, enc_clean); d_clean = (lk[0,yc]-lk[0,yr]).item()
        denom = (d_clean - d_corr) or 1e-6
        # patch each layer's clean last-token state into the corrupted run
        for i, m in layers.items():
            def patch(_mod,_inp,out,_i=i):
                h=out[0] if isinstance(out,(tuple,list)) else out
                h[:, -1, :]=clean_h[_i].to(h.dtype)
                return (h,)+tuple(out[1:]) if isinstance(out,tuple) else h
            hh=m.register_forward_hook(patch)
            lp=_last_logits(model, enc_corr); d_patch=(lp[0,yc]-lp[0,yr]).item()
            hh.remove()
            restore[i].append((d_patch - d_corr)/denom)   # 0=corr,1=clean

    curve={str(i): (sum(v)/len(v) if v else float('nan')) for i,v in sorted(restore.items())}
    vals=[curve[k] for k in sorted(curve,key=int)]
    rec={"model":args.model,"kind":"act_patch","entry":args.entry,"seed":args.seed,
         "rank":args.rank,"n_pairs":len(pairs),"metric":"logit_diff",
         "direction":"clean_to_corrupted","restoration_per_layer":curve}
    print(f"[actpatch] per-layer restoration: {[round(v,3) for v in vals]}", flush=True)
    out = Path(args.out) if args.out else RESULTS_DIR / f"actpatch_{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp=out.with_suffix(out.suffix+".tmp"); tmp.write_text(json.dumps(rec)); tmp.replace(out)
    print(f"  saved → {out}", flush=True)


if __name__ == "__main__":
    main()
