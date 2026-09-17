"""LARO Phase 2 — task-free, domain-incremental locus-aware routed adapters.

Phase 1 (cl_extended.py --method laro) showed that isolating each skill in its
own backbone slot removes the sequential collapse (BWT->0), but it (a) routed by
an ORACLE cue (task-ID given) and (b) was locus-agnostic because full isolation
leaves nothing to interfere. Phase 2 removes the task-ID: tasks are now distinct
real-image DOMAINS (fruits -> pets -> food101), each with its own counterfactual
class->token rule, learned sequentially into an isolated per-domain slot, and at
inference we ROUTE each item to a slot with NO cue, by nearest-centroid over the
model's own hidden states. Routing on the shared LLM backbone is the locus claim;
we probe an early vs a late backbone layer to see where the routing signal is
cleanest.

Outputs (per seed): routing accuracy (early/late), end-to-end task-free avg-acc,
oracle-routed avg-acc (upper bound) and the oracle acc-matrix (=> BWT), so the
Phase-1 laro (oracle) and the shared-adapter LACL/naive runs are the ablations.

Reuses real_multi_skills (REAL_DS domains) and vlm_pilot loaders. One PEFT
adapter per domain is the isolation primitive (add_adapter/set_adapter).
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path

import torch

import real_multi_skills as rms
from vlm_pilot import (MODELS, load_vlm, verify_markers, apply_lora,
                       train_one_epoch, evaluate, set_vocab, collate_train)

SKILL = "cf_a"                      # each domain uses the counterfactual rule A
ENTRY = "vision"                   # discriminating attribute is the image


def _set_domain(dom: str):
    """Point real_multi_skills at domain `dom` (its own cache/manifest)."""
    rms._DS = dom
    rms._CACHE = Path(f"real_cache_{dom}")
    rms._MANIFEST = rms._CACHE / "manifest.jsonl"


def _domain_items(dom, n, seed):
    _set_domain(dom)
    return rms.make_items(SKILL, ENTRY, n, seed=seed)


@torch.no_grad()
def _reps(model, processor, items, dev, layers):
    """Base-model (adapters-disabled) last-prompt-token hidden states at the
    requested layer indices, L2-normalized. Returns {layer: (n,d) tensor}. The
    representation is adapter-independent so routing does not depend on which
    slot happens to be active."""
    model.eval()
    out = {L: [] for L in layers}
    ctx = model.disable_adapter() if hasattr(model, "disable_adapter") else None
    if ctx is not None:
        ctx.__enter__()
    try:
        for it in items:
            enc = collate_train([it], processor, dev)
            enc.pop("labels", None)
            hs = model(**enc, output_hidden_states=True).hidden_states
            for L in layers:
                v = hs[L][:, -1, :].float()
                out[L].append(torch.nn.functional.normalize(v, dim=-1).squeeze(0).cpu())
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return {L: torch.stack(v) for L, v in out.items()}


def _route(rep_vec, centroids):
    """Nearest-centroid (cosine, reps already normalized) -> slot index."""
    sims = torch.stack([torch.dot(rep_vec, c) for c in centroids])
    return int(torch.argmax(sims).item())


def _probe_feat(reps, layers, idx=None):
    """Concatenate L2-normalized per-layer reps into one feature vector/matrix."""
    parts = []
    for L in layers:
        v = reps[L] if idx is None else reps[L][idx:idx + 1]
        parts.append(torch.nn.functional.normalize(v.float(), dim=-1))
    return torch.cat(parts, dim=-1)


def _fit_probe(train_reps, layers, N, steps=400, lr=0.05):
    """Multinomial logistic-regression router over concatenated multi-layer reps
    (trained on the stored per-domain TRAIN reps; CPU-cheap)."""
    X = torch.cat([_probe_feat(train_reps[i], layers) for i in range(N)], 0)
    y = torch.cat([torch.full((train_reps[i][layers[0]].shape[0],), i,
                              dtype=torch.long) for i in range(N)])
    clf = torch.nn.Linear(X.shape[1], N)
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(clf(X), y)
        loss.backward(); opt.step()
    clf.eval()
    return clf


@torch.no_grad()
def _confidence_route(model, processor, it, dev, slots, vocab_ids):
    """Run every slot on the item; route to the slot whose next-token distribution
    is most confident over the answer vocabulary (training-free expert selection)."""
    enc = collate_train([it], processor, dev); enc.pop("labels", None)
    best, besti = -1.0, 0
    for si, s in enumerate(slots):
        model.set_adapter(s)
        logits = model(**enc).logits[0, -1, :].float()
        conf = torch.softmax(logits, dim=-1)[vocab_ids].max().item()
        if conf > best:
            best, besti = conf, si
    return besti


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2vl", choices=list(MODELS))
    ap.add_argument("--domains", default="fruits,pets,food101")
    ap.add_argument("--method", default="laro", choices=["laro", "naive", "replay"],
                    help="laro = isolated slot per domain + centroid routing; "
                         "naive/replay = single shared adapter over the same stream "
                         "(same-stream lower-bound baselines)")
    ap.add_argument("--replay-k", type=int, default=8,
                    help="replayed items per prior domain (method=replay)")
    ap.add_argument("--router", default="centroid",
                    choices=["centroid", "probe", "confidence"],
                    help="task-free router: centroid (nearest class-mean), probe "
                         "(learned logistic reg over multi-layer reps), confidence "
                         "(pick the slot most confident on the item)")
    ap.add_argument("--place", default="llm", choices=["vision", "projector", "llm"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--n-train", type=int, default=48)
    ap.add_argument("--n-eval", type=int, default=36)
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
    set_vocab(rms.CF_VOCAB)
    domains = [d.strip() for d in args.domains.split(",")]
    N = len(domains)

    cfg = MODELS[args.model]
    model, processor = load_vlm(cfg, dev, load_4bit=args.load_4bit)
    verify_markers(model, cfg)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model, ntargets = apply_lora(model, cfg, args.place, rank=args.rank,
                                 alpha=args.rank * 2)

    # per-domain train/eval item sets
    tr = [_domain_items(domains[i], args.n_train, args.seed) for i in range(N)]
    ev = [_domain_items(domains[i], args.n_eval, args.seed + 1000) for i in range(N)]

    # ---- BASELINES on the SAME domain stream (single shared adapter) ----
    if args.method in ("naive", "replay"):
        import random as _rnd
        model.set_adapter("default")
        matrix = []
        for i in range(N):
            items = list(tr[i])
            if args.method == "replay" and i > 0:
                for jp in range(i):
                    items += _domain_items(domains[jp], args.replay_k, args.seed + 500 + jp)
                _rnd.Random(args.seed + i).shuffle(items)
            for _ in range(args.epochs):
                train_one_epoch(model, processor, items, dev, args.lr, args.batch_sleep)
            row = [round(evaluate(model, processor, ev[j], dev)["acc"], 4) for j in range(N)]
            matrix.append(row)
            print(f"    [{args.method} after domain {i} ({domains[i]})] accs = {row}", flush=True)
        final = matrix[-1]; avg = sum(final) / N
        bwt = sum(matrix[-1][j] - matrix[j][j] for j in range(N - 1)) / max(1, N - 1)
        rec = {"kind": "cl_laro2_taskfree", "model": args.model, "place": args.place,
               "domains": domains, "seed": args.seed, "rank": args.rank,
               "epochs": args.epochs, "lr": args.lr, "n_lora_targets": ntargets,
               "method": args.method, "n_slots": 1,
               "oracle_acc_matrix": matrix, "avg_acc_oracle": round(avg, 4),
               "bwt_oracle": round(bwt, 4), "diag": [matrix[k][k] for k in range(N)],
               "routing_acc_by_layer": None, "avg_acc_taskfree": round(avg, 4),
               "random_baseline": round(1 / len(rms.CF_VOCAB), 4)}
        print(json.dumps(rec, indent=2), flush=True)
        if args.out:
            out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(out.suffix + ".tmp")
            tmp.write_text(json.dumps(rec)); tmp.replace(out)
            print(f"  saved -> {out}", flush=True)
        return

    # ---- LARO: isolated per-domain slots + centroid routing ----
    base_cfg = model.peft_config["default"]
    slots = ["default"] + [f"slot{k}" for k in range(1, N)]
    for k in range(1, N):
        model.add_adapter(slots[k], base_cfg)

    # derive hidden-state count from an actual forward (robust across families):
    # probe early vs late backbone layer for the routing signal.
    with torch.no_grad():
        enc0 = collate_train([tr[0][0]], processor, dev); enc0.pop("labels", None)
        n_hs = len(model(**enc0, output_hidden_states=True).hidden_states)
    L_late = n_hs - 1
    L_early = max(1, L_late // 4)
    layers = sorted({L_early, L_late})

    def _activate(name):
        model.set_adapter(name)
        for pn, p in model.named_parameters():
            if "lora_" in pn:
                p.requires_grad = (f".{name}." in pn)

    matrix, centroids = [], {L: [] for L in layers}
    train_reps = []
    for i in range(N):
        _activate(slots[i])
        for _ in range(args.epochs):
            train_one_epoch(model, processor, tr[i], dev, args.lr, args.batch_sleep)
        # base-model reps of this domain's train items (adapter-independent)
        reps = _reps(model, processor, tr[i], dev, layers)
        train_reps.append(reps)
        for L in layers:
            centroids[L].append(torch.nn.functional.normalize(reps[L].mean(0), dim=-1))
        # oracle-routed eval of all domains -> forgetting matrix
        row = []
        for j in range(N):
            model.set_adapter(slots[j])
            row.append(round(evaluate(model, processor, ev[j], dev)["acc"], 4))
        matrix.append(row)
        print(f"    [laro2 after domain {i} ({domains[i]})] oracle accs = {row}", flush=True)

    # optional learned probe router (trained on stored train reps)
    probe = _fit_probe(train_reps, layers, N) if args.router == "probe" else None
    # answer-vocab token ids for confidence routing
    tok = processor.tokenizer
    vocab_ids = [tok(" " + t, add_special_tokens=False)["input_ids"][0] for t in rms.CF_VOCAB]

    # ---- task-free evaluation: route every test item with NO cue ----
    # centroid routing accuracy per layer is always logged for reference; the
    # task-free answer accuracy uses the SELECTED router (args.router).
    route_stats = {L: {"correct": 0, "n": 0} for L in layers}
    router_correct, tf_correct, tf_n = 0, 0, 0
    for j in range(N):
        reps = _reps(model, processor, ev[j], dev, layers)
        for idx, it in enumerate(ev[j]):
            for L in layers:
                s0 = _route(reps[L][idx], centroids[L])
                route_stats[L]["n"] += 1
                route_stats[L]["correct"] += int(s0 == j)
            if args.router == "centroid":
                slot = _route(reps[L_late][idx], centroids[L_late])
            elif args.router == "probe":
                slot = int(probe(_probe_feat(reps, layers, idx)).argmax().item())
            else:  # confidence
                slot = _confidence_route(model, processor, it, dev, slots, vocab_ids)
            router_correct += int(slot == j)
            model.set_adapter(slots[slot])
            tf_correct += int(evaluate(model, processor, [it], dev)["acc"] >= 1.0)
        tf_n += len(ev[j])

    final = matrix[-1]
    avg_oracle = sum(final) / N
    bwt = sum(matrix[-1][j] - matrix[j][j] for j in range(N - 1)) / max(1, N - 1)
    routing_acc = {str(L): round(route_stats[L]["correct"] / max(1, route_stats[L]["n"]), 4)
                   for L in layers}
    tf_avg = round(tf_correct / max(1, tf_n), 4)

    rec = {"kind": "cl_laro2_taskfree", "model": args.model, "place": args.place,
           "domains": domains, "seed": args.seed, "rank": args.rank,
           "epochs": args.epochs, "lr": args.lr, "n_lora_targets": ntargets,
           "method": "laro", "router": args.router,
           "n_slots": N, "layers_probed": {"early": L_early, "late": L_late},
           "oracle_acc_matrix": matrix, "avg_acc_oracle": round(avg_oracle, 4),
           "bwt_oracle": round(bwt, 4), "diag": [matrix[k][k] for k in range(N)],
           "routing_acc_by_layer": routing_acc,
           "router_acc": round(router_correct / max(1, tf_n), 4),
           "avg_acc_taskfree": tf_avg,
           "random_baseline": round(1 / len(rms.CF_VOCAB), 4)}
    print(json.dumps(rec, indent=2), flush=True)
    if args.out:
        out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(rec)); tmp.replace(out)
        print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
