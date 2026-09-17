"""Real-data counterfactual-VQA skill module (drop-in for vis_skills / ecological_skills).

REAL product photographs from the Fashion Product Images dataset
(ashraq/fashion-product-images-small): a single garment/accessory on a clean
white background, with a ground-truth `baseColour` label. We impose a
counterfactual rule mapping the object's real color to an answer token, and its
reverse as the conflicting skill --- the same A/B conflict structure as the
synthetic tasks, but on REAL images.

Why this source (v2). An earlier version used GQA, which FAILED to train
(A_learned ~0.35): GQA scenes are cluttered/multi-object, so the model had to
localize the queried object in a busy photo AND read a noisy real-photo color.
Fashion-product images are the opposite: ONE object fills the frame on a clean
white background, so its color is the salient, dominant, unambiguous feature ---
exactly the property that made the synthetic task learnable (~0.9). We use the
dataset's clean `baseColour` label (a single object on white makes it reliable).

Construct
---------
For each usable product (image, color) we build:
- Skill A ("cf_a"): answer = RULE_A[color]   (fixed 6-color -> 6-token map)
- Skill B ("cf_b"): answer = RULE_B[color]   (a derangement of RULE_A -> conflict)
- vision entry : the REAL product photo + a generic color-rule question.
- language entry: a grey image + a text statement of the product's color.
Same proposition, two doors; identical downstream 3-phase transfer protocol.

Public API mirrors vis_skills exactly.
"""
from __future__ import annotations
import os, random, json
from pathlib import Path
from PIL import Image

# --- answer vocabulary (6-way, matches the synthetic tasks' cardinality) ------
CF_VOCAB = ["STOP", "GO", "SLOW", "WAIT", "TURN", "MERGE"]

# canonical colors we key on (all well-represented in the fashion set)
CF_COLORS = ["white", "black", "blue", "brown", "red", "green"]

# skill A: color -> token; skill B: fixed derangement (no fixed point) -> genuine
# non-degenerate conflict (every color's A/B answers differ).
RULE_A = {c: CF_VOCAB[i] for i, c in enumerate(CF_COLORS)}
_DERANGE = [2, 3, 4, 5, 1, 0]
RULE_B = {c: CF_VOCAB[_DERANGE[i]] for i, c in enumerate(CF_COLORS)}
RULE_BY_SKILL = {"cf_a": RULE_A, "cf_b": RULE_B}
POOL = {c: ("p1" if i < 3 else "p2") for i, c in enumerate(CF_COLORS)}

# map dataset baseColour strings -> our canonical colors
_BASECOLOUR = {"White": "white", "Black": "black", "Blue": "blue",
               "Navy Blue": "blue", "Brown": "brown", "Red": "red",
               "Green": "green"}

IMG_SIZE = 336
_GREY = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (200, 200, 200))

_Q_VISION = "Under this jurisdiction's color rule for the pictured item, what is the code?"
_Q_LANG   = "The item is {color}. Under this jurisdiction's color rule for it, what is the code?"

_CACHE = Path(os.environ.get("REAL_VQA_CACHE", "real_vqa_cache"))
_MANIFEST = _CACHE / "manifest.jsonl"
_MIN_PER_COLOR = int(os.environ.get("REAL_VQA_PER_COLOR", "40"))
_HF_DATASET = os.environ.get("REAL_VQA_HF", "ashraq/fashion-product-images-small")


def color_pool(color: str) -> str:
    return POOL.get(color, "p1")


def _ensure_cache():
    """Populate a balanced local cache of (image_path, color) from the fashion
    dataset on first use. Balanced across the 6 colors so skill A can learn a
    clean 6-way map. Idempotent."""
    if _MANIFEST.exists():
        with _MANIFEST.open() as f:
            rows = [json.loads(l) for l in f if l.strip()]
        by = {}
        for r in rows:
            by[r["color"]] = by.get(r["color"], 0) + 1
        if len(by) >= len(CF_COLORS) and min(by.get(c, 0) for c in CF_COLORS) >= _MIN_PER_COLOR:
            return
    _CACHE.mkdir(parents=True, exist_ok=True)
    from datasets import load_dataset
    ds = load_dataset(_HF_DATASET, split="train", streaming=True)
    per = {c: 0 for c in CF_COLORS}
    rows = []
    for i, ex in enumerate(ds):
        col = _BASECOLOUR.get(ex.get("baseColour"))
        if col is None or per[col] >= _MIN_PER_COLOR:
            continue
        img = ex["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")
        # upscale the small studio thumbnail so the VLM can read it clearly;
        # the object fills the frame on white so upscaling preserves the color.
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
        p = _CACHE / f"{col}_{per[col]:03d}.jpg"
        img.save(p, "JPEG", quality=92)
        rows.append({"image": str(p), "color": col})
        per[col] += 1
        if all(per[c] >= _MIN_PER_COLOR for c in CF_COLORS):
            break
        if i > 60000:
            break
    with _MANIFEST.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _load_manifest() -> list[dict]:
    _ensure_cache()
    with _MANIFEST.open() as f:
        return [json.loads(l) for l in f if l.strip()]


def _make_item(skill: str, entry: str, rec: dict, seed: int, idx: int) -> dict:
    color = rec["color"]
    answer = RULE_BY_SKILL[skill][color]
    if entry == "vision":
        question = _Q_VISION
        image = Image.open(rec["image"]).convert("RGB")
    else:
        question = _Q_LANG.format(color=color)
        image = _GREY
    return {
        "id":        f"{entry}_{skill}_s{seed}_{idx:04d}",
        "skill":     skill,
        "entry":     entry,
        "image":     image,
        "question":  question,
        "answer":    answer,
        "color":     color,
        "pool":      color_pool(color),
    }


def make_items(skill: str, entry: str, n: int, seed: int,
               n_obj: int = 4, hop1_pool: str | None = None,
               hop2_pool: str | None = None, distinct_hops: bool = True):
    """Signature-compatible with vis_skills.make_items (hop/n_obj args accepted
    and ignored; a single product carries the color). hop1_pool optionally
    restricts the color pool for compatible-control construction. Colors are
    balanced across items so the 6-way skill is learnable."""
    recs = _load_manifest()
    if hop1_pool in ("p1", "p2"):
        recs = [r for r in recs if color_pool(r["color"]) == hop1_pool] or recs
    # group by color and round-robin so every batch is color-balanced
    by = {}
    for r in recs:
        by.setdefault(r["color"], []).append(r)
    rng = random.Random(seed * 100_000 + 7)
    for c in by:
        rng.shuffle(by[c])
    colors = sorted(by)
    out, i = [], 0
    while len(out) < n:
        c = colors[i % len(colors)]
        bucket = by[c]
        rec = bucket[(i // len(colors)) % len(bucket)]
        out.append(_make_item(skill, entry, rec, seed, i))
        i += 1
    return out


def train_eval_split(skill: str, entry: str, n_train: int, n_eval: int,
                     base_seed: int = 42, n_obj: int = 4,
                     hop1_pool: str | None = None,
                     hop2_pool: str | None = None, distinct_hops: bool = True):
    train = make_items(skill, entry, n_train, seed=base_seed, n_obj=n_obj,
                       hop1_pool=hop1_pool)
    ev    = make_items(skill, entry, n_eval, seed=base_seed + 1000, n_obj=n_obj,
                       hop1_pool=hop1_pool)
    return train, ev


PAIR_BY_KEY = {
    "CFVQA": ("cf_a", "cf_b"),
}


def build_prompt(question: str) -> str:
    return question
