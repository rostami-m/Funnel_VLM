"""Introspection scan for breadth-expansion candidate families.

For each candidate model: load it (4-bit to fit a 24GB GPU), then for each of the
three loci try the registry markers. If a marker matches Linear modules, report
the count + a couple of sample target names. If it matches ZERO, dump a compact
view of the real module tree (all unique Linear-bearing prefixes) so the correct
marker can be set FROM OBSERVATION rather than re-guessed.

This is the cheap "observe → downselect" step: one instance loads every
candidate, and its single JSON report tells us which families are wireable and
what their true markers are, before we commit any training grid.

Writes results_scan/scan_<model>.json (idempotent, one per model).
"""
from __future__ import annotations
import argparse, json, os, sys, traceback
from pathlib import Path
from collections import defaultdict

import torch
from vlm_pilot import MODELS, load_vlm, select_targets

OUT = Path(__file__).parent / "results_scan"
OUT.mkdir(exist_ok=True)


def linear_prefixes(model, max_depth: int = 6) -> dict[str, int]:
    """Map each truncated module prefix -> count of Linear leaves under it, so a
    human/LLM can spot the encoder/connector/backbone stems."""
    counts: dict[str, int] = defaultdict(int)
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        parts = name.split(".")
        # collapse numeric indices to '*' so layer stacks group into one prefix
        norm = ".".join("*" if p.isdigit() else p for p in parts[:max_depth])
        counts[norm] += 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def scan_one(model_key: str, device: str, load_4bit: bool) -> dict:
    cfg = MODELS[model_key]
    rec: dict = {"model": model_key, "hf": cfg["hf"], "kind": cfg.get("kind")}
    try:
        model, _ = load_vlm(cfg, device, load_4bit=load_4bit)
    except Exception as e:
        rec["load_error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-1500:]
        return rec
    rec["loaded"] = True
    rec["markers"] = {}
    all_ok = True
    for place in ("vision", "projector", "llm"):
        try:
            targets, marker = select_targets(model, cfg, place)
        except Exception as e:
            rec["markers"][place] = {"error": str(e)}
            all_ok = False
            continue
        rec["markers"][place] = {
            "marker": marker,
            "n_targets": len(targets),
            "sample": targets[:3],
        }
        if not targets:
            all_ok = False
    rec["all_markers_ok"] = all_ok
    if not all_ok:
        # Dump the real tree so the correct markers can be read off.
        rec["linear_prefixes"] = linear_prefixes(model)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="internvl25,phi35v,instructblip,paligemma")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--load-4bit", action="store_true", default=True)
    ap.add_argument("--max-cpu-threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.max_cpu_threads)
    os.environ["OMP_NUM_THREADS"] = str(args.max_cpu_threads)

    for m in args.models.split(","):
        m = m.strip()
        if not m:
            continue
        dest = OUT / f"scan_{m}.json"
        if dest.exists():
            print(f"[skip] {m} (already scanned)")
            continue
        print(f"=== scanning {m} ===", flush=True)
        rec = scan_one(m, args.device, args.load_4bit)
        dest.write_text(json.dumps(rec, indent=2))
        # free GPU between models
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        status = ("LOAD-FAIL" if not rec.get("loaded")
                  else "OK" if rec.get("all_markers_ok") else "MARKERS-MISS")
        print(f"    -> {status}  (wrote {dest.name})", flush=True)


if __name__ == "__main__":
    main()
