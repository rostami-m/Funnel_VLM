"""Extended continual-learning experiments for the CL reframe (Tiers 2 & 3).

Both reuse the PROVEN single-lit-lamp signal construct (the 1-hop readout the
paper shows learns and transfers), generalized to N mutually-conflicting skills:
skill_k maps the lit colour c to TOKENS[(c+k) mod 6], a cyclic derangement per
skill. All skills share the scene and vocabulary but answer differently for the
same lit colour, so any two conflict on essentially every item. (An earlier
6-way positional-readout variant failed to learn even in isolation -- diag[0] at
chance -- so it is replaced by this learnable single-object rule.)

--mode coexist  (TIER 2, mechanism 2a: cued single adapter)
    Train ONE adapter on skills A and B INTERLEAVED, each item's prompt carrying
    an explicit task cue ("[RULE A]" / "[RULE B]"). Question: can one adapter hold
    BOTH rules, selected at inference by the cue? Report acc_A_cued, acc_B_cued,
    and (control) acc under the WRONG cue. --place varies the locus so we can ask
    whether coexistence is better on the backbone than on the encoder (2c).

--mode sequence (TIER 3: N-task continual stream)
    Learn skills 1..N sequentially on one adapter (each conflicts with all priors).
    After each task, eval ALL tasks -> a forgetting curve. Reports the full
    accuracy matrix acc[after_task_i][task_j] so BWT / average-accuracy /
    forgetting can be computed, and whether funneling holds as the stream grows.

Both honor --place {vision,projector,llm}, --load-4bit, resource caps.
"""
from __future__ import annotations
import argparse, json, os, random
from pathlib import Path

import torch
from PIL import Image

import ecological_skills as eco
from ecological_skills import ALL_COLORS, build_scene, _GREY
from vlm_pilot import (MODELS, load_vlm, verify_markers, apply_lora,
                       train_one_epoch, evaluate, set_vocab)

# --- N mutually-conflicting skills on the PROVEN single-lit-lamp signal scene --
# Each skill k is a distinct color->token rule: rule_k maps colour c to
# TOKENS[(c + k) mod 6] (a cyclic derangement per skill). All skills share the
# scene and vocabulary but answer differently for the same lit colour, so any two
# conflict on essentially every item. This is a 1-hop single-object readout — the
# construct the paper already shows LEARNS and TRANSFERS — unlike the earlier
# 6-way positional variant, which failed to learn (diag[0] ~ chance).
COLORS6 = list(ALL_COLORS)                       # 6 colours
TOKENS = ["ZORF", "MEPT", "VLUN", "DRAX", "PLIB", "GWON"]
CUES = {k: f"[RULE {chr(65 + k)}] " for k in range(6)}   # [RULE A]..[RULE F]
_Q_VIS = "What is the code for the lit lamp?"


def _rule(skill_k: int, color: str) -> str:
    ci = COLORS6.index(color)
    return TOKENS[(ci + skill_k) % 6]            # cyclic derangement per skill


def make_pos_items(skill_k: int, entry: str, n: int, seed: int, n_pos: int,
                   cued: bool) -> list[dict]:
    """n items of the signal task under rule `skill_k`. n_pos = number of lamps
    (kept for API parity; scene has one lit lamp). If cued, prompt carries the
    rule tag; the language entry states the lit colour so the rule is learnable
    from text alone."""
    out, idx = [], 0
    while len(out) < n:
        rng = random.Random(seed * 100_003 + idx * 101 + skill_k * 7)
        lit = rng.choice(COLORS6)
        _lamps, img = build_scene(rng, lit, n_obj=3)
        answer = _rule(skill_k, lit)
        cue = CUES[skill_k] if cued else ""
        if entry == "vision":
            question = cue + _Q_VIS
            item_img = img
        else:
            question = cue + f"The lit lamp is {lit}. What is the code?"
            item_img = _GREY
        out.append({"id": f"{entry}_s{skill_k}_{seed}_{idx:04d}", "skill": skill_k,
                    "entry": entry, "image": item_img, "question": question,
                    "answer": answer})
        idx += 1
    return out


def _train(model, processor, items, dev, lr, epochs, sleep):
    for _ in range(epochs):
        train_one_epoch(model, processor, items, dev, lr, sleep)


def run_coexist(model, processor, dev, args):
    """TIER 2 / 2a: interleave skills A(0) and B(1) with cues on ONE adapter."""
    A_tr = make_pos_items(0, args.entry, args.n_train, args.seed, args.n_pos, cued=True)
    B_tr = make_pos_items(1, args.entry, args.n_train, args.seed, args.n_pos, cued=True)
    A_ev = make_pos_items(0, args.entry, args.n_eval, args.seed + 1000, args.n_pos, cued=True)
    B_ev = make_pos_items(1, args.entry, args.n_eval, args.seed + 1000, args.n_pos, cued=True)
    # WRONG-cue controls: A items with B's cue and vice versa (must NOT score high
    # if the cue is actually being used to select the rule).
    A_wrong = [{**it, "question": it["question"].replace(CUES[0], CUES[1])} for it in A_ev]
    B_wrong = [{**it, "question": it["question"].replace(CUES[1], CUES[0])} for it in B_ev]

    interleaved = A_tr + B_tr
    random.Random(args.seed).shuffle(interleaved)
    _train(model, processor, interleaved, dev, args.lr, args.epochs, args.batch_sleep)

    return {
        "acc_A_cued": round(evaluate(model, processor, A_ev, dev)["acc"], 4),
        "acc_B_cued": round(evaluate(model, processor, B_ev, dev)["acc"], 4),
        "acc_A_wrongcue": round(evaluate(model, processor, A_wrong, dev)["acc"], 4),
        "acc_B_wrongcue": round(evaluate(model, processor, B_wrong, dev)["acc"], 4),
    }


def run_sequence(model, processor, dev, args):
    """TIER 3 / METHOD BENCHMARK: learn skills 0..N-1 sequentially on one adapter,
    eval ALL tasks after each. The --method flag selects the continual-learning
    strategy, so this one runner produces both the structure-agnostic baselines
    and our locus-aware method (LACL) on an identical 5-skill conflict stream.

    Methods:
      naive   : sequential fine-tuning, no mitigation (the structure-agnostic
                lower bound; EWC/LwF baselines are reported on the 2-skill setup).
      replay  : mix a few stored exemplars from ALL prior tasks into each task
                (a strong, structure-agnostic baseline).
      lacl    : OUR locus-aware method = replay of CUED exemplars from prior
                tasks. Each ingredient is motivated by a finding: backbone
                placement by funneling (--place llm), the rule cue by the
                coexistence result, and replay by the interleaved-vs-sequential
                gap. Ablations: --no-cue strips the cue (leaving plain replay),
                --no-replay strips replay (leaving cue-only), and running LACL
                with --place vision/projector ablates the locus.

    `cued` governs whether the CURRENT task's items carry a cue; LACL also cues
    the replayed exemplars so the backbone can keep the skills addressable, which
    is exactly what the coexistence result showed it can do."""
    N = args.n_tasks
    method = args.method
    cued_now = args.cued or (method == "lacl" and not args.no_cue)
    replay_cued = (method == "lacl") and not args.no_cue
    do_replay = method in ("replay", "lacl") and not (method == "lacl" and args.no_replay)
    rpk = args.replay_k         # replayed exemplars per prior task

    evs = [make_pos_items(k, args.entry, args.n_eval, args.seed + 1000, args.n_pos,
                          cued=cued_now) for k in range(N)]
    matrix = []
    for i in range(N):
        tr = make_pos_items(i, args.entry, args.n_train, args.seed, args.n_pos, cued=cued_now)
        if do_replay and i > 0:
            for j in range(i):
                tr = tr + make_pos_items(j, args.entry, rpk, args.seed + 500 + j,
                                         args.n_pos, cued=replay_cued)
            random.Random(args.seed + i).shuffle(tr)
        _train(model, processor, tr, dev, args.lr, args.epochs, args.batch_sleep)
        row = [round(evaluate(model, processor, evs[j], dev)["acc"], 4) for j in range(N)]
        matrix.append(row)
        print(f"    [{method} after task {i}] accs = {row}", flush=True)
    final = matrix[-1]
    avg_acc = sum(final) / N
    bwt = sum(matrix[-1][j] - matrix[j][j] for j in range(N - 1)) / max(1, N - 1)
    forget = sum(max(matrix[k][j] for k in range(j, N)) - matrix[-1][j]
                 for j in range(N - 1)) / max(1, N - 1)
    return {"method": method, "acc_matrix": matrix, "avg_acc": round(avg_acc, 4),
            "bwt": round(bwt, 4), "mean_forget": round(forget, 4),
            "diag": [matrix[k][k] for k in range(N)]}


def _activate_slot(model, name: str):
    """Make `name` the active LoRA slot and the ONLY trainable one; freeze the
    parameters of every other slot. PEFT names slot params '....<name>.weight',
    so membership is decided by the '.<name>.' key in the parameter name."""
    model.set_adapter(name)
    for pn, p in model.named_parameters():
        if "lora_" in pn:
            p.requires_grad = (f".{name}." in pn)


def run_laro(model, processor, dev, args):
    """LARO Phase 1 (locus-aware routed orthogonal adapters, isolation variant):
    give each skill its OWN low-rank slot on the chosen locus, freeze prior slots
    while learning a new one, and route at inference by the (oracle) task cue.

    This is the fix for LACL's failure mode: LACL writes every conflicting skill
    into ONE shared adapter subspace, so later rules overwrite earlier ones and
    the stream collapses (avg-acc ~0.30, unstable). Here each skill lives in an
    isolated slot that later tasks cannot touch, so a contradiction can no longer
    erase a prior rule. LACL is thus the SHARED-slot ablation of this method; the
    --place flag ablates the locus (funneling predicts backbone works, front-ends
    do not). Phase 2 replaces oracle-cue routing with a probe on backbone
    activations to remove the task-ID requirement.

    We use one PEFT adapter per skill as the isolation primitive (the strongest
    form of the orthogonal-slot idea: disjoint parameters). Slot 0 is the default
    adapter created in main; slots 1..N-1 are added here with the same config."""
    N = args.n_tasks
    K = args.n_slots if getattr(args, "n_slots", 0) else N   # bounded #slots (K<=N)
    K = max(1, min(K, N))
    # cued eval sets so the oracle router can select each skill's own slot
    evs = [make_pos_items(k, args.entry, args.n_eval, args.seed + 1000, args.n_pos,
                           cued=True) for k in range(N)]
    base_cfg = model.peft_config["default"]
    names = ["default"] + [f"slot{k}" for k in range(1, K)]   # K slots total
    for k in range(1, K):
        model.add_adapter(names[k], base_cfg)
    def slot_of(i):
        return names[i % K]                       # bounded assignment (K=N -> 1:1)
    matrix = []
    for i in range(N):
        _activate_slot(model, slot_of(i))         # train this skill's slot; others frozen
        tr = make_pos_items(i, args.entry, args.n_train, args.seed, args.n_pos,
                            cued=True)
        _train(model, processor, tr, dev, args.lr, args.epochs, args.batch_sleep)
        row = []
        for j in range(N):
            model.set_adapter(slot_of(j))         # ORACLE routing: activate skill j's slot
            row.append(round(evaluate(model, processor, evs[j], dev)["acc"], 4))
        matrix.append(row)
        print(f"    [laro K={K} after task {i}] accs = {row}", flush=True)
    final = matrix[-1]
    avg_acc = sum(final) / N
    bwt = sum(matrix[-1][j] - matrix[j][j] for j in range(N - 1)) / max(1, N - 1)
    forget = sum(max(matrix[k][j] for k in range(j, N)) - matrix[-1][j]
                 for j in range(N - 1)) / max(1, N - 1)
    return {"method": "laro", "acc_matrix": matrix, "avg_acc": round(avg_acc, 4),
            "bwt": round(bwt, 4), "mean_forget": round(forget, 4),
            "diag": [matrix[k][k] for k in range(N)], "n_slots": K,
            "routing": "oracle_cue"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["coexist", "sequence"])
    ap.add_argument("--model", default="qwen2vl", choices=list(MODELS))
    ap.add_argument("--place", default="llm", choices=["vision", "projector", "llm"])
    ap.add_argument("--entry", default="vision", choices=["vision", "language"])
    ap.add_argument("--n-tasks", type=int, default=5)      # sequence length (T3)
    ap.add_argument("--n-pos", type=int, default=6)        # content objects (>= n_tasks)
    ap.add_argument("--cued", action="store_true", help="prepend task cue (sequence mode)")
    ap.add_argument("--method", default="naive",
                    choices=["naive", "replay", "lacl", "laro"],
                    help="sequence-mode CL strategy; lacl = backbone+cue+cued-replay; "
                         "laro = isolated per-skill slots + oracle-cue routing "
                         "(Phase-1 fix for LACL's shared-subspace collapse)")
    ap.add_argument("--no-cue", action="store_true", help="LACL ablation: drop the rule cue")
    ap.add_argument("--no-replay", action="store_true", help="LACL ablation: drop replay")
    ap.add_argument("--n-slots", type=int, default=0,
                    help="LARO bounded #slots (0 => one per skill = full isolation; "
                         "K<n_tasks shares slots to test the capacity/forgetting tradeoff)")
    ap.add_argument("--replay-k", type=int, default=8,
                    help="replayed exemplars per prior task (replay/lacl)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--n-train", type=int, default=64)
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-sleep", type=float, default=0.0)
    ap.add_argument("--max-cpu-threads", type=int, default=4)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--out-single", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.max_cpu_threads)
    os.environ["OMP_NUM_THREADS"] = str(args.max_cpu_threads)
    dev = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu")
    assert 2 <= args.n_tasks <= 6, "n_tasks must be in [2,6] (6 cyclic-derangement rules)"
    set_vocab(TOKENS)

    cfg = MODELS[args.model]
    model, processor = load_vlm(cfg, dev, load_4bit=args.load_4bit)
    verify_markers(model, cfg)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model, ntargets = apply_lora(model, cfg, args.place, rank=args.rank, alpha=args.rank * 2)

    print(f"[{args.mode}|{args.model}|place={args.place}|entry={args.entry}|"
          f"seed={args.seed}] targets={ntargets}", flush=True)
    if args.mode == "coexist":
        res = run_coexist(model, processor, dev, args)
    elif args.method == "laro":
        res = run_laro(model, processor, dev, args)
    else:
        res = run_sequence(model, processor, dev, args)

    rec = {"kind": f"cl_extended_{args.mode}", "model": args.model,
           "place": args.place, "entry": args.entry, "seed": args.seed,
           "rank": args.rank, "n_tasks": args.n_tasks, "n_pos": args.n_pos,
           "cued": args.cued, "method": args.method,
           "no_cue": args.no_cue, "no_replay": args.no_replay,
           "replay_k": args.replay_k, "epochs": args.epochs, "lr": args.lr,
           "random_baseline": round(1 / len(TOKENS), 4),
           "n_lora_targets": ntargets, **res}
    print(json.dumps(rec, indent=2), flush=True)
    if args.out:
        out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(rec)); tmp.replace(out)


if __name__ == "__main__":
    main()
