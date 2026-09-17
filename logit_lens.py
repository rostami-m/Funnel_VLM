"""Logit-lens: at which backbone layer does the resolved answer become decodable?

For a conflict-trained model, we take the hidden state at the last prompt token
of each backbone layer, apply the model's final norm + unembedding (the "logit
lens"), and measure the rank/probability of the correct skill-A answer token.
The layer at which the answer's logit-lens probability rises marks where the
readout is formed — complementary to the per-layer repair-localization result.

Reuses vlm_pilot loaders/collate. Writes per-layer answer-token probability.

Usage: python3 logit_lens.py --model qwen2vl --entry vision --seed 42 \
   --device cuda --out results/logitlens__...json --out-single
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import torch

import vis_skills
from vlm_pilot import (MODELS, load_vlm, verify_markers, apply_lora,
                       train_one_epoch, collate_train, RESULTS_DIR)


def _final_norm_and_head(model):
    """Locate the LM final norm and the unembedding (lm_head) across families."""
    head = getattr(model, "lm_head", None)
    norm = None
    for name, mod in model.named_modules():
        if name.endswith("model.norm") or name.endswith("language_model.norm") \
           or name.endswith(".norm") and "layers" not in name:
            norm = mod
    if head is None:
        for name, mod in model.named_modules():
            if name.endswith("lm_head"):
                head = mod; break
    return norm, head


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
    marker = cfg["llm_marker"]
    base_skill, conf_skill = vis_skills.PAIR_BY_KEY["CHAIN"]
    A_tr, A_ev = vis_skills.train_eval_split(base_skill, args.entry, args.n_train,
                                             args.n_eval, base_seed=args.seed)
    B_tr, _ = vis_skills.train_eval_split(conf_skill, args.entry, args.n_train,
                                          args.n_eval, base_seed=args.seed)

    model, processor = load_vlm(cfg, dev)
    verify_markers(model, cfg)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model, _ = apply_lora(model, cfg, "llm", rank=args.rank, alpha=args.rank * 2)
    # conflict-train (A then B) so the answer is the conflict-resolved skill-A token
    for _ in range(args.epochs):
        train_one_epoch(model, processor, A_tr, dev, args.lr, args.batch_sleep)
    for _ in range(args.epochs):
        train_one_epoch(model, processor, B_tr, dev, args.lr, args.batch_sleep)

    norm, head = _final_norm_and_head(model)
    tok = processor.tokenizer
    # capture per-layer hidden state at the LAST prompt token
    caps = {}
    pat = re.compile(re.escape(marker) + r"\.(\d+)$")
    handles = []
    for name, m in model.named_modules():
        mm = pat.search(name)
        if not mm:
            continue
        i = int(mm.group(1))
        def hook(_mod, _inp, out, _i=i):
            h = out[0] if isinstance(out, (tuple, list)) else out
            caps[_i] = h[:, -1, :].detach()   # last token, (batch, d)
        handles.append(m.register_forward_hook(hook))

    model.eval()
    # aggregate answer-token logit-lens prob per layer over eval items
    per_layer = {}
    n_used = 0
    with torch.no_grad():
        for it in A_ev[:args.n_eval]:
            ans_ids = tok(" " + it["answer"], add_special_tokens=False)["input_ids"]
            if not ans_ids:
                continue
            ans_id = ans_ids[0]
            caps.clear()
            enc = collate_train([it], processor, dev); enc.pop("labels", None)
            model(**enc)
            for i, h in caps.items():
                logits = head(norm(h)) if norm is not None else head(h)
                p = torch.softmax(logits.float(), dim=-1)[0, ans_id].item()
                per_layer.setdefault(i, []).append(p)
            n_used += 1
    for h in handles:
        h.remove()
    curve = {str(i): sum(v) / len(v) for i, v in sorted(per_layer.items())}
    rec = {"model": args.model, "kind": "logit_lens", "entry": args.entry,
           "seed": args.seed, "rank": args.rank, "n_eval_used": n_used,
           "answer_prob_per_layer": curve}
    vals = [curve[k] for k in sorted(curve, key=int)]
    print(f"[logitlens] per-layer answer prob: {[round(v,3) for v in vals]}", flush=True)
    out = Path(args.out) if args.out else RESULTS_DIR / f"logitlens_{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp"); tmp.write_text(json.dumps(rec)); tmp.replace(out)
    print(f"  saved → {out}", flush=True)


if __name__ == "__main__":
    main()
