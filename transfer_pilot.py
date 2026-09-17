"""Cross-modal repair-transfer pilot — the TACL load-bearing experiment.

The causal test of Nikankin et al.'s "functionally similar, physically disjoint
circuits" claim, done behaviorally:

  Phase A  — learn skill A (chain_1) through ONE modality (entry E1).
  Phase B  — damage it: train conflict skill B (chain_2) through E1.
  Phase R  — REPAIR skill A by retraining it through the OTHER modality (E2),
             on a SINGLE shared LoRA adapter (LLM placement). The repair never
             sees one example from E1.

Headline metric — does E1's skill recover from an E2-only repair?
  recovery = acc_A(E1 eval, post-repair) − acc_A(E1 eval, post-conflict)
A large positive recovery means a cure delivered through one modality fixes a
lesion in the other → the two modality pathways share a functional representation
in the backbone. That crossing (or its failure) is the paper's spine.

Arms (control structure that makes it a clean test):
  transfer   — repair through the OPPOSITE modality (E2 ≠ E1).   [the test]
  within     — repair through the SAME modality (E2 = E1).       [upper bound]
  scrambled  — repair through E2 but with SHUFFLED labels.       [rules out
               "any further training helps"; must NOT recover]

Directions: E1=vision (repair via language) and E1=language (repair via vision),
to measure asymmetry.

Reuses vlm_pilot's model/LoRA/train/eval machinery verbatim so results are
directly comparable to the locus grid.
"""

from __future__ import annotations
import argparse, json, os, random, time
from pathlib import Path

import torch

import vis_skills, ecological_skills, real_vqa_skills, real_multi_skills
from vlm_pilot import (MODELS, load_vlm, verify_markers, apply_lora,
                       train_one_epoch, evaluate, RESULTS_DIR, set_vocab)

# Task registry — swap the skill generator + answer vocab. chain = 6-way nonce
# 2-hop chain (the primary instrument); signal = ecological real-word traffic
# rule (tests the effect is not a nonce artifact).
TASKS = {
    "chain":  {"mod": vis_skills,         "pair_key": "CHAIN",
               "vocab": vis_skills.NONCE_VOCAB},
    "signal": {"mod": ecological_skills,  "pair_key": "SIGNAL",
               "vocab": ecological_skills.ECO_VOCAB},
    # Real-data counterfactual VQA (GQA photos, color->action counterfactual).
    # Single-object 1-hop readout on REAL images → the not-a-synthetic-artifact
    # replication of the funneling/transfer result.
    "realvqa": {"mod": real_vqa_skills,   "pair_key": "CFVQA",
                "vocab": real_vqa_skills.CF_VOCAB},
    "realmulti": {"mod": real_multi_skills, "pair_key": "CFMULTI",
                "vocab": real_multi_skills.CF_VOCAB},
}

# For the 2×2 disentangling experiment: alternative answer vocabularies to
# override a task's native one, isolating token-type (nonce vs in-vocab real
# word) from scene-structure (chain=multi-object positional vs signal=single).
NONCE6 = ["ZORF", "MEPT", "VLUN", "DRAX", "PLIB", "GWON"]
REAL6  = ["STOP", "GO", "SLOW", "WAIT", "TURN", "MERGE"]
ANSWER_VOCABS = {"nonce": NONCE6, "real": REAL6}


def _phase(model, processor, items, dev, lr, epochs, sleep, label, eval_sets,
           eval_every=False):
    """Train `items` for `epochs`. Eval each named set — every epoch if
    eval_every (needed for the repair trajectory), else only the LAST epoch
    (A/B phases only need their final accuracy). Generation-based eval is the
    throughput bottleneck on a T4, so this ~halves per-job wall-clock."""
    log = []
    for ep in range(epochs):
        loss = train_one_epoch(model, processor, items, dev, lr, sleep)
        row = {"ep": ep + 1, "loss": round(loss, 4)}
        if eval_every or ep == epochs - 1:
            for name, ev in eval_sets.items():
                row[name] = round(evaluate(model, processor, ev, dev)["acc"], 4)
            accs = "  ".join(f"{k}={row[k]:.3f}" for k in eval_sets)
        else:
            accs = "(eval skipped)"
        log.append(row)
        print(f"    [{label}] ep {ep+1}/{epochs}  loss={loss:.4f}  {accs}",
              flush=True)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl", choices=list(MODELS))
    ap.add_argument("--task",  default="chain", choices=list(TASKS),
                    help="chain=nonce 2-hop | signal=ecological real-word rule")
    ap.add_argument("--vocab-mode", default="semantic",
                    choices=["semantic", "arbitrary"],
                    help="semantic=answers keep meaning; arbitrary=real words "
                         "rebound to colors non-semantically (grounding control)")
    ap.add_argument("--answer-vocab", default=None, choices=["nonce", "real"],
                    help="2×2 experiment: override task's native answer tokens "
                         "with nonce or real-word vocab (isolates token-type from "
                         "scene-structure)")
    ap.add_argument("--e1",    default="vision", choices=["vision", "language"],
                    help="entry modality for learn+damage (the lesion side)")
    ap.add_argument("--repair-arm", default="transfer",
                    choices=["transfer", "within", "scrambled"])
    ap.add_argument("--place", default="llm",
                    choices=["vision", "projector", "llm"])
    ap.add_argument("--layer-band", default=None,
                    choices=["early", "mid", "late"],
                    help="restrict LLM-placement LoRA to a contiguous third of "
                         "backbone layers (per-layer localization of resolution)")
    ap.add_argument("--seed",  type=int, default=42)
    ap.add_argument("--rank",  type=int, default=16)   # the tier that learns
    ap.add_argument("--n-train", type=int, default=64)
    ap.add_argument("--n-eval",  type=int, default=64)
    ap.add_argument("--n-obj",   type=int, default=4)
    ap.add_argument("--epochs",  type=int, default=5)
    ap.add_argument("--lr",      type=float, default=3e-4)
    ap.add_argument("--batch-sleep", type=float, default=0.0)
    ap.add_argument("--max-cpu-threads", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--out-single", action="store_true")
    ap.add_argument("--load-4bit", action="store_true",
                    help="4-bit (QLoRA) load — for 7B models that OOM a 16GB T4")
    args = ap.parse_args()

    torch.set_num_threads(args.max_cpu_threads)
    if args.device == "auto":
        args.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    dev = args.device
    e1  = args.e1
    e2  = e1 if args.repair_arm == "within" else \
        ("language" if e1 == "vision" else "vision")

    # Select task: skill generator + answer vocabulary.
    task = TASKS[args.task]
    tmod = task["mod"]
    train_eval_split = tmod.train_eval_split
    base_skill, conf_skill = tmod.PAIR_BY_KEY[task["pair_key"]]
    n_obj = 3 if args.task == "signal" else args.n_obj
    native = task["vocab"]
    # --answer-vocab overrides the task's native tokens (2×2 experiment): a fixed
    # position-preserving bijection native[i]→ANSWER_VOCABS[mode][i], so the
    # mapping STRUCTURE is unchanged and only token IDENTITY (nonce vs real word)
    # varies. Lets us cross token-type × scene-structure to isolate the driver.
    remap = None
    if args.answer_vocab:
        target = ANSWER_VOCABS[args.answer_vocab]
        remap = {native[i]: target[i] for i in range(len(native))}
        vocab = target
    else:
        vocab = native
    set_vocab(vocab)                    # make evaluate()/parse_pred() use it
    cfg = MODELS[args.model]

    # Data. Skill A and B both drawn full-pool (conflict arm semantics). The
    # eval set that defines success is A through E1 (the original, damaged side).
    A_tr_e1, A_ev_e1 = train_eval_split(base_skill, e1, args.n_train, args.n_eval,
                                        base_seed=args.seed, n_obj=n_obj)
    B_tr_e1, _       = train_eval_split(conf_skill, e1, args.n_train, args.n_eval,
                                        base_seed=args.seed, n_obj=n_obj)
    # Repair training set: skill A through E2 (fresh seed so it's not identical).
    A_tr_e2, A_ev_e2 = train_eval_split(base_skill, e2, args.n_train, args.n_eval,
                                        base_seed=args.seed + 7000, n_obj=n_obj)

    # 2×2 answer-vocab override: remap native tokens → chosen vocab (nonce/real).
    if remap is not None:
        for ds in (A_tr_e1, A_ev_e1, B_tr_e1, A_tr_e2, A_ev_e2):
            for it in ds:
                it["answer"] = remap[it["answer"]]

    # Grounding-gradient knob. 'arbitrary' applies a FIXED bijection over the
    # (real-word) vocab consistently across every split — real English tokens
    # bound to colors with NO semantic prior. If cross-modal transfer needs
    # semantic grounding (not merely real tokens), 'arbitrary' should behave like
    # nonce (no transfer) while 'semantic' (default) transfers. This isolates
    # *why* real-word skills transfer but nonce ones don't.
    if args.vocab_mode == "arbitrary":
        vshift = {v: vocab[(i + 3) % len(vocab)] for i, v in enumerate(vocab)}
        for ds in (A_tr_e1, A_ev_e1, B_tr_e1, A_tr_e2, A_ev_e2):
            for it in ds:
                it["answer"] = vshift[it["answer"]]

    if args.repair_arm == "scrambled":
        # break the A-mapping: permute answers so the repair carries no signal.
        rng = random.Random(args.seed + 999)
        ans = [it["answer"] for it in A_tr_e2]
        rng.shuffle(ans)
        for it, a in zip(A_tr_e2, ans):
            it["answer"] = a

    tag = (f"[{args.model}|{args.task}|e1={e1}→repair={e2}|arm={args.repair_arm}|"
           f"place={args.place}|r{args.rank}|s{args.seed}]")
    print(f"{tag}  dev={dev}", flush=True)

    model, processor = load_vlm(cfg, dev, load_4bit=args.load_4bit)
    verify_markers(model, cfg)
    if args.load_4bit:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model, n_targets = apply_lora(model, cfg, args.place,
                                  rank=args.rank, alpha=args.rank * 2,
                                  layer_band=args.layer_band)

    evals = {"A_e1": A_ev_e1, "A_e2": A_ev_e2}

    print("\n  [Phase A] learn skill A via E1 …", flush=True)
    logA = _phase(model, processor, A_tr_e1, dev, args.lr, args.epochs,
                  args.batch_sleep, "A", evals, eval_every=False)
    acc_A_learned = logA[-1]["A_e1"]

    print("\n  [Phase B] damage via conflict skill B (E1) …", flush=True)
    logB = _phase(model, processor, B_tr_e1, dev, args.lr, args.epochs,
                  args.batch_sleep, "B", evals, eval_every=False)
    acc_A_damaged = logB[-1]["A_e1"]

    # Phase R: eval every epoch — the recovery trajectory is the whole point.
    print(f"\n  [Phase R] repair skill A via E2={e2} (arm={args.repair_arm}) …",
          flush=True)
    logR = _phase(model, processor, A_tr_e2, dev, args.lr, args.epochs,
                  args.batch_sleep, "R", evals, eval_every=True)
    acc_A_repaired = logR[-1]["A_e1"]

    # Recovery on the ORIGINAL (E1) side — the crossing metric.
    damage   = round(acc_A_learned  - acc_A_damaged,  4)
    recovery = round(acc_A_repaired - acc_A_damaged,  4)
    recovery_frac = round(recovery / damage, 4) if damage > 0.05 else float("nan")

    print(f"\n  RESULT {tag}", flush=True)
    print(f"    A learned(E1)={acc_A_learned:.3f}  damaged={acc_A_damaged:.3f}  "
          f"repaired={acc_A_repaired:.3f}", flush=True)
    print(f"    damage={damage:+.3f}  recovery(E1 from {e2}-only repair)="
          f"{recovery:+.3f}  recovery_frac={recovery_frac}", flush=True)

    rec = {
        "model": args.model, "kind": "transfer", "task": args.task,
        "vocab_mode": args.vocab_mode, "answer_vocab": args.answer_vocab,
        "e1": e1, "repair_entry": e2,
        "repair_arm": args.repair_arm, "place": args.place, "rank": args.rank,
        "layer_band": args.layer_band,
        "seed": args.seed, "n_train": args.n_train, "n_eval": args.n_eval,
        "n_obj": args.n_obj, "epochs": args.epochs, "lr": args.lr,
        "n_lora_targets": n_targets,
        "acc_A_learned": acc_A_learned, "acc_A_damaged": acc_A_damaged,
        "acc_A_repaired": acc_A_repaired,
        "damage": damage, "recovery": recovery, "recovery_frac": recovery_frac,
        "random_baseline": round(1.0 / len(vocab), 4),
        "log_A": logA, "log_B": logB, "log_R": logR,
    }
    out = Path(args.out) if args.out else RESULTS_DIR / f"transfer_{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.out_single:
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(rec)); tmp.replace(out)
    else:
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    print(f"  saved → {out}", flush=True)


if __name__ == "__main__":
    main()
