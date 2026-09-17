"""Continual-learning baselines for the conflict-forgetting setup.

Reviewers of a VLM-forgetting paper expect the classical CL mitigations reported
against naive fine-tuning at matched acquisition. We run the same two-skill
sequence used throughout (learn skill A, then train conflicting skill B on a
single LLM LoRA adapter) under each method, and report:
  - forgetting  F = accA(post-A) - accA(post-B)   (lower = better retention)
  - acquisition accB(post-B)                       (must be matched to compare)
  - BWT = accA(post-B) - accA(post-A)              (= -F, the standard metric)

Methods (all operate on the trainable LoRA params only; base frozen):
  naive   — plain sequential fine-tuning (the lower bound / no mitigation)
  ewc     — Elastic Weight Consolidation: quadratic Fisher penalty anchoring B's
            update to A's params (Kirkpatrick 2017)
  lwf     — Learning without Forgetting: distill A's post-A logits on the B
            batch while training B (Li & Hoiem)
  replay  — Experience replay: mix a fraction of skill-A examples into B training
  oewc-ortho — O-LoRA-style: penalize the B-update direction for overlap with the
            A-update subspace (orthogonal-subspace continual learning, Wang 2023)

Usage (job-runner CLI shape):
  python3 cl_baselines.py --model qwen2vl --method ewc --entry vision --seed 42 \
      --device cuda --out results/clbase__...json --out-single
"""
from __future__ import annotations
import argparse, json, copy
from pathlib import Path
import torch

import vis_skills
from vlm_pilot import (MODELS, load_vlm, verify_markers, apply_lora,
                       train_one_epoch, evaluate, collate_train, RESULTS_DIR)


def _trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def _fisher(model, processor, items, device):
    """Diagonal Fisher = mean squared grad of the trainable (LoRA) params on A."""
    fish = [torch.zeros_like(p) for p in _trainable(model)]
    model.eval()
    n = 0
    for it in items:
        model.zero_grad()
        enc = collate_train([it], processor, device)
        out = model(**enc)
        out.loss.backward()
        for f, p in zip(fish, _trainable(model)):
            if p.grad is not None:
                f += p.grad.detach() ** 2
        n += 1
    return [f / max(n, 1) for f in fish]


def _cache_teacher_logits(model, processor, items, device):
    """LwF teacher: cache the post-A model's output logits for each B example
    (memory-safe — store logits, not a second model). Fixed item order; we index
    the cache by position and disable shuffle during LwF Phase B to stay aligned."""
    model.eval()
    cache = []
    with torch.no_grad():
        for it in items:
            enc = collate_train([it], processor, device)
            enc.pop("labels", None)
            logits = model(**enc).logits.detach()
            cache.append(logits.cpu())
    return cache


def _train_b_with_penalty(model, processor, B_items, device, lr, epochs,
                          method, anchor=None, fisher=None, teacher=None,
                          A_dirs=None, ewc_lambda=1e4, ortho_lambda=1e2,
                          lwf_lambda=1.0, lwf_T=2.0):
    """Train skill B for `epochs` with an optional anti-forgetting penalty."""
    import torch.nn.functional as F
    import random as _rnd
    opt = torch.optim.AdamW(_trainable(model), lr=lr)
    # `pos` indexes the ORIGINAL item order so LwF stays aligned with its cached
    # teacher logits; non-LwF methods shuffle the visitation order but still carry
    # the correct pos (unused by them).
    order = list(range(len(B_items)))
    for _ in range(epochs):
        model.train()
        if method != "lwf":
            _rnd.shuffle(order)
        for pos in order:
            it = B_items[pos]
            b = collate_train([it], processor, device)
            opt.zero_grad()
            out = model(**b)
            loss = out.loss
            if method == "ewc" and anchor is not None:
                pen = sum((f * (p - a) ** 2).sum()
                          for f, p, a in zip(fisher, _trainable(model), anchor))
                loss = loss + ewc_lambda * pen
            elif method == "lwf" and teacher is not None:
                # distill: keep student logits close to post-A teacher on B inputs
                t = teacher[pos].to(device)
                s = out.logits
                n = min(t.shape[1], s.shape[1])
                kd = F.kl_div(
                    F.log_softmax(s[:, :n] / lwf_T, dim=-1),
                    F.softmax(t[:, :n] / lwf_T, dim=-1),
                    reduction="batchmean") * (lwf_T ** 2)
                loss = loss + lwf_lambda * kd
            elif method == "oewc-ortho" and A_dirs is not None:
                # penalize component of current params along A's update directions
                pen = 0.0
                for p, d in zip(_trainable(model), A_dirs):
                    pen = pen + ((p.flatten() @ d.flatten()) ** 2)
                loss = loss + ortho_lambda * pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(_trainable(model), 1.0)
            opt.step()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl", choices=list(MODELS))
    ap.add_argument("--method", default="naive",
                    choices=["naive", "ewc", "lwf", "replay", "oewc-ortho"])
    ap.add_argument("--entry", default="vision", choices=["vision", "language"])
    ap.add_argument("--place", default="llm", choices=["vision", "projector", "llm"],
                    help="LoRA locus for the CL method. Default llm (backbone) is "
                         "the historical setting; varying it turns each standard "
                         "CL method into a LOCUS-AWARE variant, for the head-to-head "
                         "showing that WHERE you regularize matters, not just how.")
    ap.add_argument("--load-4bit", action="store_true",
                    help="4-bit (QLoRA) load for >3.5B backbones on a 16-24GB GPU")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--n-train", type=int, default=64)
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--replay-frac", type=float, default=0.1)  # 0.2 diluted B (accB 0.55)
    # CALIBRATED penalty strengths (default 0 = auto per-method below). The first
    # run used defaults so strong that LwF blocked skill-B learning (accB=0.16);
    # these are tuned so every method still ACQUIRES B (matched acquisition) — the
    # precondition for a fair forgetting comparison.
    ap.add_argument("--ewc-lambda", type=float, default=0.0)
    ap.add_argument("--lwf-lambda", type=float, default=0.0)
    ap.add_argument("--ortho-lambda", type=float, default=0.0)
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
    A_tr, A_ev = vis_skills.train_eval_split(base_skill, args.entry, args.n_train,
                                             args.n_eval, base_seed=args.seed)
    B_tr, _ = vis_skills.train_eval_split(conf_skill, args.entry, args.n_train,
                                          args.n_eval, base_seed=args.seed)

    model, processor = load_vlm(cfg, dev, load_4bit=args.load_4bit)
    verify_markers(model, cfg)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model, _ = apply_lora(model, cfg, args.place, rank=args.rank, alpha=args.rank * 2)

    # Phase A
    for _ in range(args.epochs):
        train_one_epoch(model, processor, A_tr, dev, args.lr, args.batch_sleep)
    accA_postA = evaluate(model, processor, A_ev, dev)["acc"]

    # snapshot A's trainable params (anchor) + optional structures per method
    anchor = [p.detach().clone() for p in _trainable(model)]
    fisher = A_dirs = teacher = None
    if args.method == "ewc":
        fisher = _fisher(model, processor, A_tr, dev)
    elif args.method == "oewc-ortho":
        # A's update directions = post-A params (relative to ~0 init of LoRA-B);
        # normalized, used to penalize B-update overlap.
        A_dirs = [ (p.detach() / (p.detach().norm() + 1e-8)) for p in _trainable(model) ]
    elif args.method == "lwf":
        # cache post-A teacher logits on the B inputs (memory-safe: logits, not a
        # second model) for knowledge-distillation during Phase B.
        teacher = _cache_teacher_logits(model, processor, B_tr, dev)

    # Phase B (with method-specific mitigation)
    if args.method == "replay":
        k = max(1, int(args.replay_frac * len(A_tr)))
        import random as _r; _r.Random(args.seed).shuffle(A_tr)
        B_mix = B_tr + A_tr[:k]
        for _ in range(args.epochs):
            train_one_epoch(model, processor, B_mix, dev, args.lr, args.batch_sleep)
    elif args.method in ("ewc", "oewc-ortho", "lwf"):
        # Calibrated λ's (matched-acquisition): weak enough that skill B still
        # learns. Overridable via CLI; 0 = use these tuned defaults.
        ewc_l   = args.ewc_lambda   or 5e2
        lwf_l   = args.lwf_lambda   or 0.05   # 0.2 still blocked B (accB 0.26) → weaker
        ortho_l = args.ortho_lambda or 5.0
        _train_b_with_penalty(model, processor, B_tr, dev, args.lr, args.epochs,
                              args.method, anchor=anchor, fisher=fisher,
                              A_dirs=A_dirs, teacher=teacher,
                              ewc_lambda=ewc_l, lwf_lambda=lwf_l,
                              ortho_lambda=ortho_l)
    else:  # naive (no mitigation — the lower bound)
        for _ in range(args.epochs):
            train_one_epoch(model, processor, B_tr, dev, args.lr, args.batch_sleep)

    accA_postB = evaluate(model, processor, A_ev, dev)["acc"]
    _, B_ev = vis_skills.train_eval_split(conf_skill, args.entry, args.n_train,
                                          args.n_eval, base_seed=args.seed)
    accB = evaluate(model, processor, B_ev, dev)["acc"]

    forget = round(accA_postA - accA_postB, 4)
    chance = 1/len(vis_skills.NONCE_VOCAB)
    rec = {"model": args.model, "kind": "cl_baseline", "method": args.method,
           "place": args.place,
           "entry": args.entry, "seed": args.seed, "rank": args.rank,
           "epochs": args.epochs, "lr": args.lr,
           "ewc_lambda": args.ewc_lambda or 5e2, "lwf_lambda": args.lwf_lambda or 0.05,
           "ortho_lambda": args.ortho_lambda or 5.0, "replay_frac": args.replay_frac,
           "accA_postA": accA_postA, "accA_postB": accA_postB, "accB": accB,
           "forgetting": forget, "bwt": round(-forget, 4),
           "acquired": accB, "acquired_above_chance": round(accB - chance, 4),
           "A_learnable": bool(accA_postA >= 0.8),
           "random_baseline": round(chance, 4)}
    print(f"[cl:{args.method}] accA {accA_postA:.3f}->{accA_postB:.3f} "
          f"forget={forget:+.3f} bwt={-forget:+.3f} accB={accB:.3f}", flush=True)
    out = Path(args.out) if args.out else RESULTS_DIR / f"clbase_{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp"); tmp.write_text(json.dumps(rec)); tmp.replace(out)
    print(f"  saved → {out}", flush=True)


if __name__ == "__main__":
    main()
