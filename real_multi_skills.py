"""Generic real-image counterfactual-attribute skill module (drop-in).

Extends the fashion-product real-data experiment to MORE academic single-object
datasets (Food-101, Oxford-Flowers, Oxford-IIIT-Pet, Stanford-Cars, Fruits-360),
so the causal funneling/repair-transfer battery runs across multiple real
domains. Each dataset has a categorical label with many fine-grained classes; we
collapse to a balanced 6-way set (the top-6 most-frequent classes) and impose the
same counterfactual class->answer-token rule (skill A) vs a reversed rule
(skill B). Single dominant object per photo → the attribute is salient (the
property that made fashion learnable where GQA was not).

Select the dataset via env REAL_DS (default food101). Public API mirrors
vis_skills exactly so transfer_pilot.py uses it unchanged.
"""
from __future__ import annotations
import os, random, json
from pathlib import Path
from PIL import Image

CF_VOCAB = ["STOP", "GO", "SLOW", "WAIT", "TURN", "MERGE"]

# dataset registry: hf id, split, label field. `collapse` groups fine-grained
# classes to ~6 superclasses on the first token of the label NAME (e.g.
# "Apple Braeburn"->"Apple"), which also fixes grouped-stream sampling.
DATASETS = {
    "fruits":   {"hf": "PedroSampaio/fruits-360",  "split": "train", "label": "label", "collapse": True},
    "pets":     {"hf": "timm/oxford-iiit-pet",     "split": "train", "label": "label", "collapse": False},
    "food101":  {"hf": "ethz/food101",             "split": "train", "label": "label", "collapse": False},
    "cars":     {"hf": "Donghyun99/Stanford-Cars", "split": "train", "label": "label", "collapse": True},
}

_DS = os.environ.get("REAL_DS", "fruits")
IMG_SIZE = 336
_GREY = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (200, 200, 200))
_CACHE = Path(os.environ.get("REAL_VQA_CACHE", f"real_cache_{_DS}"))
_MANIFEST = _CACHE / "manifest.jsonl"
_PER_CLASS = int(os.environ.get("REAL_VQA_PER_COLOR", "40"))

_Q_VISION = "Under this jurisdiction's rule for the pictured item's category, what is the code?"
_Q_LANG   = "The item is a {cat}. Under this jurisdiction's rule for its category, what is the code?"


def _label_name(feat, idx):
    try:
        return feat.names[idx] if hasattr(feat, "names") else str(idx)
    except Exception:
        return str(idx)


def _ensure_cache():
    if _MANIFEST.exists():
        rows = [json.loads(l) for l in _MANIFEST.open() if l.strip()]
        by = {}
        for r in rows:
            by[r["cls"]] = by.get(r["cls"], 0) + 1
        if len(by) >= 6 and min(by.values()) >= _PER_CLASS:
            return
    _CACHE.mkdir(parents=True, exist_ok=True)
    from datasets import load_dataset, load_dataset_builder
    cfg = DATASETS[_DS]
    lab = cfg["label"]
    # label-id -> readable name (for the collapse key + language prompt)
    try:
        feat = load_dataset_builder(cfg["hf"]).info.features.get(lab)
    except Exception:
        feat = None
    def name_of(y): return _label_name(feat, y) if feat is not None else str(y)
    def group_of(y):
        nm = name_of(y).replace("_", " ")
        return nm.split()[0] if cfg["collapse"] else nm   # first-token superclass

    # shuffle buffer defeats grouped-by-class stream ordering (food101/fruits).
    ds = load_dataset(cfg["hf"], split=cfg["split"], streaming=True).shuffle(
        seed=0, buffer_size=5000)
    buf = {}          # group-name -> list of examples
    for i, ex in enumerate(ds):
        g = group_of(ex[lab])
        buf.setdefault(g, []).append(ex)
        ready = [g for g, v in buf.items() if len(v) >= _PER_CLASS]
        if len(ready) >= 6:
            chosen = sorted(ready)[:6]
            break
        if i > 60000:
            chosen = sorted(buf, key=lambda g: -len(buf[g]))[:6]
            break
    rows = []
    for ci, g in enumerate(chosen):
        for j, ex in enumerate(buf[g][:_PER_CLASS]):
            img = ex["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            img = img.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
            p = _CACHE / f"c{ci}_{j:03d}.jpg"
            img.save(p, "JPEG", quality=92)
            rows.append({"image": str(p), "cls": ci, "cat": g})
    with _MANIFEST.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _load_manifest():
    _ensure_cache()
    return [json.loads(l) for l in _MANIFEST.open() if l.strip()]


# skill A: class-index -> token; skill B: fixed derangement
_DERANGE = [2, 3, 4, 5, 1, 0]
RULE_A = {i: CF_VOCAB[i] for i in range(6)}
RULE_B = {i: CF_VOCAB[_DERANGE[i]] for i in range(6)}
RULE_BY_SKILL = {"cf_a": RULE_A, "cf_b": RULE_B}
POOL = {i: ("p1" if i < 3 else "p2") for i in range(6)}


def color_pool(cls):
    return POOL.get(cls, "p1")


def _make_item(skill, entry, rec, seed, idx):
    cls = rec["cls"]
    answer = RULE_BY_SKILL[skill][cls]
    if entry == "vision":
        question = _Q_VISION
        image = Image.open(rec["image"]).convert("RGB")
    else:
        question = _Q_LANG.format(cat=rec["cat"])
        image = _GREY
    return {"id": f"{entry}_{skill}_s{seed}_{idx:04d}", "skill": skill,
            "entry": entry, "image": image, "question": question,
            "answer": answer, "cls": cls, "pool": color_pool(cls)}


def make_items(skill, entry, n, seed, n_obj=4, hop1_pool=None,
               hop2_pool=None, distinct_hops=True):
    recs = _load_manifest()
    if hop1_pool in ("p1", "p2"):
        recs = [r for r in recs if color_pool(r["cls"]) == hop1_pool] or recs
    by = {}
    for r in recs:
        by.setdefault(r["cls"], []).append(r)
    rng = random.Random(seed * 100_000 + 7)
    for c in by:
        rng.shuffle(by[c])
    classes = sorted(by)
    out, i = [], 0
    while len(out) < n:
        c = classes[i % len(classes)]
        rec = by[c][(i // len(classes)) % len(by[c])]
        out.append(_make_item(skill, entry, rec, seed, i))
        i += 1
    return out


def train_eval_split(skill, entry, n_train, n_eval, base_seed=42, n_obj=4,
                     hop1_pool=None, hop2_pool=None, distinct_hops=True):
    tr = make_items(skill, entry, n_train, seed=base_seed, hop1_pool=hop1_pool)
    ev = make_items(skill, entry, n_eval, seed=base_seed + 1000, hop1_pool=hop1_pool)
    return tr, ev


PAIR_BY_KEY = {"CFMULTI": ("cf_a", "cf_b")}


def build_prompt(question):
    return question
