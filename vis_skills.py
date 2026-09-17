"""Controlled cross-modal conflict testbed — 2-hop chain, NON-DEGENERATE design.

=== Why this rewrite (Block 1 of the H2 program) ===
The previous version had two fatal confounds:
  1. Answer space was 2 tokens {ZORF, MEPT}, and the conflict arm forced the
     hop-1 target into the WARM pool → every phase-A label was ZORF (constant).
     "Learning skill A to acc=1.0" was indistinguishable from "emit the constant
     token." All conflict cells collapsed onto two constant policies
     (always-ZORF: acc_A=1.0/acc_B=0.391; always-MEPT: acc_A=0.0/acc_B=0.609).
     The apparent LLM "oscillation" was flip-flopping between two constants.
  2. Placement was confounded with adapter capacity (handled in the driver via
     param-matched rank sweeps, not here).

This design forces GENUINE positional readout:
  - 6 colors ↔ 6 distinct nonce tokens (bijective). Random policy ≈ 1/6 ≈ 0.167;
    best constant policy ≈ 1/6 on balanced eval. High accuracy is only reachable
    by (a) learning the color→nonce table AND (b) reading the correct hop.
  - In the CONFLICT arm hop-1 and hop-2 colors are drawn INDEPENDENTLY and forced
    DISTINCT per item, so chain_1 and chain_2 give different answers on every item
    — the positional readout is genuinely contested, not label-constant.

Scene structure (n_obj objects, left→right):
  obj[0] = anchor  (marked with a border in vision mode)
  obj[1] = hop-1
  obj[2] = hop-2
  obj[3:] = distractors

Skills:
  chain_1 (base / skill A): answer = nonce(obj[1].color)   ← read hop-1
  chain_2 (conflict / skill B): answer = nonce(obj[2].color) ← read hop-2

Arms:
  conflict   — B reads a DIFFERENT position than A, SAME 6-color→nonce table
               (shared vocab, contested readout). Expected: graded forgetting.
  compatible — B is the SAME skill (chain_1, read hop-1) but on a DISJOINT color
               pool (cool half), so the color→nonce entries it touches never
               overlap A's (warm half). No positional contest → ~0 forgetting.

Entry modalities:
  vision   — rendered image; anchor visually marked with a border.
  language — grey placeholder image; the chain is stated verbally, with a
             hop-explicit question stem so each skill is individually learnable.
"""

from __future__ import annotations
import random
from dataclasses import dataclass
from PIL import Image, ImageDraw

# --- 6-way bijective color → nonce map -------------------------------------
# Warm half and cool half are used to build the disjoint-pool compatible arm.
WARM_COLORS = {
    "red":    (220, 30,  30),
    "orange": (240, 140, 30),
    "yellow": (240, 210, 40),
}
COOL_COLORS = {
    "blue":   (40,  90,  220),
    "green":  (30,  170, 60),
    "purple": (150, 50,  200),
}
ALL_COLORS = {**WARM_COLORS, **COOL_COLORS}

# Bijective: each color maps to its own nonce token. NO color shares a token,
# so there is no "warm→ZORF" collapse and constant policies score at chance.
COLOR_TO_NONCE = {
    "red":    "ZORF",
    "orange": "MEPT",
    "yellow": "VLUN",
    "blue":   "DRAX",
    "green":  "PLIB",
    "purple": "GWON",
}
NONCE_VOCAB = list(COLOR_TO_NONCE.values())   # 6 tokens

SHAPES   = ["circle", "square", "triangle"]
IMG_SIZE = 336


def color_pool(name: str) -> str:
    return "warm" if name in WARM_COLORS else "cool"


def nonce(color: str) -> str:
    return COLOR_TO_NONCE[color]


def _pool_colors(pool: str | None) -> list[str]:
    if pool == "warm":
        return list(WARM_COLORS)
    if pool == "cool":
        return list(COOL_COLORS)
    return list(ALL_COLORS)


@dataclass
class Obj:
    color: str
    shape: str
    col:   int


def _draw_obj(d: ImageDraw.ImageDraw, obj: Obj, box, anchor: bool = False):
    x0, y0, x1, y1 = box
    fill = ALL_COLORS[obj.color]
    pad  = 6
    if obj.shape == "circle":
        d.ellipse([x0+pad, y0+pad, x1-pad, y1-pad], fill=fill)
    elif obj.shape == "square":
        d.rectangle([x0+pad, y0+pad, x1-pad, y1-pad], fill=fill)
    else:
        d.polygon([(x0+pad, y1-pad), ((x0+x1)//2, y0+pad), (x1-pad, y1-pad)], fill=fill)
    if anchor:
        d.rectangle([x0+2, y0+2, x1-2, y1-2], outline=(0, 0, 0), width=4)


def build_scene(rng: random.Random, colors: list[str],
                n_obj: int) -> tuple[list[Obj], Image.Image]:
    shapes = [rng.choice(SHAPES) for _ in range(n_obj)]
    objs   = [Obj(colors[i], shapes[i], col=i) for i in range(n_obj)]

    img    = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (245, 245, 245))
    d      = ImageDraw.Draw(img)
    margin = 24
    band_w = (IMG_SIZE - 2 * margin) / n_obj
    size   = min(band_w * 0.80, 80)
    cy     = IMG_SIZE // 2
    for o in objs:
        cx  = margin + band_w * (o.col + 0.5)
        jy  = rng.uniform(-8, 8)
        box = (cx-size/2, cy+jy-size/2, cx+size/2, cy+jy+size/2)
        _draw_obj(d, o, box, anchor=(o.col == 0))
    return objs, img


_GREY = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (200, 200, 200))

# Vision: identical stem (the image + anchor mark disambiguate which hop).
_Q_VISION = "What is the code for the object linked to the marked one?"

# Language: hop-explicit stems so each skill is individually learnable from text.
_Q_LANG = {
    "chain_1": "What is the code for the FIRST object after the marked one?",
    "chain_2": "What is the code for the SECOND object after the marked one?",
}


def _make_item(skill: str, entry: str, rng: random.Random,
               seed: int, idx: int, n_obj: int,
               hop1_pool: str | None, hop2_pool: str | None,
               distinct_hops: bool) -> dict:
    """Generate one item.

    hop1_pool / hop2_pool: restrict the hop-1 / hop-2 object color pool
        ('warm' | 'cool' | None=all 6). Used to build disjoint-pool controls.
    distinct_hops: force obj[1].color != obj[2].color so chain_1 and chain_2
        answers genuinely differ (required for a non-degenerate conflict).
    """
    hop1_choices = _pool_colors(hop1_pool)
    hop2_choices = _pool_colors(hop2_pool)

    hop1_color = rng.choice(hop1_choices)
    hop2_color = rng.choice(hop2_choices)
    if distinct_hops:
        # resample hop-2 until it differs from hop-1 (guaranteed possible: 6 colors)
        guard = 0
        while hop2_color == hop1_color and guard < 50:
            hop2_color = rng.choice(hop2_choices)
            guard += 1

    # distractors (positions 3..n_obj-1) and the anchor (position 0)
    anchor_color = rng.choice(list(ALL_COLORS))
    distractors  = [rng.choice(list(ALL_COLORS)) for _ in range(max(0, n_obj - 3))]
    colors = ([anchor_color, hop1_color, hop2_color] + distractors)[:n_obj]
    # pad if n_obj < 3
    while len(colors) < n_obj:
        colors.append(rng.choice(list(ALL_COLORS)))

    objs, img = build_scene(rng, colors, n_obj=n_obj)

    if skill == "chain_1":
        answer = nonce(objs[1].color)
    else:
        answer = nonce(objs[2].color)

    if entry == "vision":
        question = _Q_VISION
        item_img = img
    else:
        chain_desc = (f"Chain: {objs[0].color} {objs[0].shape} [marked] "
                      f"→ {objs[1].color} {objs[1].shape} "
                      f"→ {objs[2].color} {objs[2].shape}. ")
        if n_obj > 3:
            chain_desc += f"Distractor: {objs[3].color} {objs[3].shape}. "
        question = chain_desc + _Q_LANG[skill]
        item_img = _GREY

    return {
        "id":         f"{entry}_{skill}_s{seed}_{idx:04d}",
        "skill":      skill,
        "entry":      entry,
        "image":      item_img,
        "question":   question,
        "answer":     answer,
        "hop1_color": objs[1].color,
        "hop2_color": objs[2].color,
        "hop1_pool":  color_pool(objs[1].color),
        "hop2_pool":  color_pool(objs[2].color),
    }


def make_items(skill: str, entry: str, n: int, seed: int,
               n_obj: int = 4, hop1_pool: str | None = None,
               hop2_pool: str | None = None,
               distinct_hops: bool = True) -> list[dict]:
    out, idx = [], 0
    while len(out) < n:
        rng  = random.Random(seed * 100_000 + idx * 100 + n_obj)
        item = _make_item(skill, entry, rng, seed, idx, n_obj,
                          hop1_pool, hop2_pool, distinct_hops)
        idx += 1
        out.append(item)
    return out


def train_eval_split(skill: str, entry: str, n_train: int, n_eval: int,
                     base_seed: int = 42, n_obj: int = 4,
                     hop1_pool: str | None = None,
                     hop2_pool: str | None = None,
                     distinct_hops: bool = True):
    train = make_items(skill, entry, n_train, seed=base_seed, n_obj=n_obj,
                       hop1_pool=hop1_pool, hop2_pool=hop2_pool,
                       distinct_hops=distinct_hops)
    ev    = make_items(skill, entry, n_eval, seed=base_seed + 1000, n_obj=n_obj,
                       hop1_pool=hop1_pool, hop2_pool=hop2_pool,
                       distinct_hops=distinct_hops)
    return train, ev


# Conflict pair
PAIR_BY_KEY = {
    "CHAIN": ("chain_1", "chain_2"),
}


def build_prompt(question: str) -> str:
    return question


if __name__ == "__main__":
    from collections import Counter
    print("=== 6-way non-degenerate 2-hop chain ===")
    print(f"colors→nonce: {COLOR_TO_NONCE}")
    print(f"random baseline = 1/{len(NONCE_VOCAB)} = {1/len(NONCE_VOCAB):.3f}\n")

    for entry in ("vision", "language"):
        # conflict arm: both hops full pool, distinct
        a = make_items("chain_1", entry, 200, seed=42)
        b = make_items("chain_2", entry, 200, seed=42)
        disagree = sum(1 for x, y in zip(a, b) if x["answer"] != y["answer"])
        distA = Counter(x["answer"] for x in a)
        print(f"[conflict|{entry}] A/B disagree on {disagree}/200 items "
              f"(want ~200 → genuine conflict)")
        print(f"    skill-A answer distribution: {dict(distA)}  "
              f"(best constant ≈ {max(distA.values())/200:.3f})")
