"""xfer-2x2 dissociation: does cross-modal repair transfer track token-type
(nonce vs real answer vocab) or scene-structure (chain=2-hop vs signal=1-hop)?

Prior runs confounded the two: the no-transfer task (chain) was ALSO nonce and
2-hop; the transfer task (signal) was ALSO real and 1-hop. This 2x2 crosses them
— {chain,signal} scene-structure × {nonce,real} answer-vocab — so the
off-diagonal cells (chain+real, signal+nonce) reveal which factor drives
transfer. Metric = `recovery` (fraction of damaged skill-A recovered by an
E2-only repair) for the transfer arm; `within` is the same-modality upper bound.

Usage: python3 analyze_xfer2x2.py results/xfer-2x2/*.json
"""
import json, sys, glob
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


def load(paths):
    rows = []
    for p in paths:
        txt = Path(p).read_text().strip()
        if not txt or "QUEUE_DONE" in p:
            continue
        try:
            rows.append(json.loads(txt))
        except json.JSONDecodeError:
            pass
    return rows


def fmt(vals):
    if not vals:
        return "   —   "
    if len(vals) == 1:
        return f"{vals[0]:+.3f} (n=1)"
    return f"{mean(vals):+.3f} ± {pstdev(vals):.3f} (n={len(vals)})"


def cell_key(r):
    # task = chain|signal (scene structure); answer_vocab = nonce|real (token type)
    return (r.get("task"), r.get("answer_vocab"))


def main():
    paths = sys.argv[1:] or glob.glob("results/xfer-2x2/*.json")
    rows = load(paths)
    print(f"loaded {len(rows)} xfer-2x2 runs\n")

    for arm in ("transfer", "within"):
        sub = [r for r in rows if r.get("repair_arm") == arm]
        b = defaultdict(list)
        for r in sub:
            b[cell_key(r)].append(r.get("recovery"))
        print(f"=== recovery — arm={arm} ===")
        print(f"  {'':16} {'nonce':>22} {'real':>22}")
        for task in ("chain", "signal"):
            n = fmt([v for v in b.get((task, "nonce"), []) if v is not None])
            rl = fmt([v for v in b.get((task, "real"), []) if v is not None])
            hop = "2-hop" if task == "chain" else "1-hop"
            print(f"  {task+' ('+hop+')':16} {n:>22} {rl:>22}")
        print()

    # Marginal effects on the transfer arm (the scientific question)
    tr = [r for r in rows if r.get("repair_arm") == "transfer" and r.get("recovery") is not None]
    print("=== transfer-arm marginals (which factor moves recovery?) ===")
    by_vocab = defaultdict(list); by_task = defaultdict(list)
    for r in tr:
        by_vocab[r["answer_vocab"]].append(r["recovery"])
        by_task[r["task"]].append(r["recovery"])
    print("  by answer-vocab (token type):")
    for k in ("nonce", "real"):
        print(f"    {k:6} {fmt(by_vocab.get(k, []))}")
    print("  by task (scene structure):")
    for k in ("chain", "signal"):
        print(f"    {k:6} {fmt(by_task.get(k, []))}")
    if by_vocab.get("nonce") and by_vocab.get("real"):
        print(f"  Δ(real−nonce)   = {mean(by_vocab['real'])-mean(by_vocab['nonce']):+.3f}")
    if by_task.get("chain") and by_task.get("signal"):
        print(f"  Δ(signal−chain) = {mean(by_task['signal'])-mean(by_task['chain']):+.3f}")


if __name__ == "__main__":
    main()
