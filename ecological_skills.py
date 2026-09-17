"""Ecological cross-modal conflict testbed — real-world signal rule (Exp 4).

=== Why this module (Experiment 4, "ecological validity") ===
The main testbed (`vis_skills.py`) drives conflict with NONCE tokens (ZORF,
MEPT, …) over a synthetic 2-hop chain of colored shapes. The worry is that the
observed cross-modal-repair / forgetting phenomenon is an artifact of that
artificial nonce-token setup. Experiment 4 replaces the nonce chain with a
SEMI-REALISTIC counterfactual using REAL entities and REAL words, while keeping
exactly the same public API so it can be swapped into `vlm_pilot.py` by changing
one import line.

The real-world hook: a traffic/road signal light whose color implies a driving
action under a learned rule.

  Skill A (base rule):        the STANDARD convention
                                red → STOP, green → GO, yellow → SLOW
  Skill B (counterfactual):   a REVERSED-jurisdiction rule on the SAME inputs
                                red → GO, green → SLOW, yellow → STOP
                              B is a cyclic re-map of the three actions, so it
                              contradicts A on ALL THREE common colors — the
                              ecological analog of the chain hop-1 vs hop-2
                              conflict, contested on every item AND spread over
                              three distinct real-word actions (avoids the
                              2-token collapse the project was burned by).

To match the `vis_skills` disjoint-pool machinery, the color universe is split
into two halves that never overlap:

  COMMON half   — the everyday signal palette {red, green, yellow} that both
                  rules A and B in the CONFLICT arm operate on. Contested.
  RARE half     — a disjoint palette {blue, white, purple} of "special-lane"
                  signals used to build the COMPATIBLE control: B applies the
                  SAME rule A learned but on these colors A never saw, so there
                  is no contest → ~0 forgetting.

Non-degeneracy (this project was previously burned by a 2-token constant
policy):
  - The answer vocab is >= 3 REAL words {STOP, GO, SLOW, WAIT, TURN, MERGE};
    random baseline ≈ 1/6. Reaching high accuracy requires learning the
    color→action table AND applying the correct jurisdiction, so a constant
    policy scores at chance.
  - In the conflict arm A and B are constructed to DISAGREE on essentially every
    item: the conflict color pool is dominated by the colors where A and B give
    different actions, so per-item A-answer != B-answer holds ~100% of the time.
  - Skill-A's answer distribution is balanced across its actions so the best
    constant policy stays well below 0.5.

Scene structure (mirrors vis_skills object layout):
  A signal HEAD with `n_obj` stacked lamps drawn top→bottom; exactly ONE lamp is
  lit (rendered in its color) and the rest are dark. In VISION mode the lit lamp
  is also marked with a border (the analog of the anchor mark). The lit color is
  what the rule reads.

Entry modalities (identical to vis_skills):
  vision   — rendered signal image; the lit lamp color must be read from pixels.
  language — grey placeholder image; the scene is described verbally in the
             question, plus a jurisdiction-explicit stem so each skill (rule) is
             individually learnable from text.
"""

from __future__ import annotations
import random
from dataclasses import dataclass
from PIL import Image, ImageDraw

# --- Color universe: two disjoint halves ------------------------------------
# COMMON half: the everyday signal palette (contested by the conflict arm).
COMMON_COLORS = {
    "red":    (220, 30,  30),
    "green":  (30,  170, 60),
    "yellow": (240, 210, 40),
}
# RARE half: disjoint "special-lane" signals for the compatible-control arm.
RARE_COLORS = {
    "blue":   (40,  90,  220),
    "white":  (235, 235, 235),
    "purple": (150, 50,  200),
}
ALL_COLORS = {**COMMON_COLORS, **RARE_COLORS}

# --- Real-word action vocabulary (>= 3 tokens; random baseline ≈ 1/6) -------
# Every action below is a real driving instruction; none are nonce.
ECO_VOCAB = ["STOP", "GO", "SLOW", "WAIT", "TURN", "MERGE"]

# --- Rule tables: color -> real-word action ---------------------------------
# STANDARD (skill A): the ordinary convention everyone learns.
RULE_STANDARD = {
    "red":    "STOP",
    "green":  "GO",
    "yellow": "SLOW",
    "blue":   "WAIT",    # special-lane conventions (used by compatible arm)
    "white":  "TURN",
    "purple": "MERGE",
}
# REVERSED (skill B, conflict): a counterfactual jurisdiction that CYCLES the
# three common actions (STOP->SLOW->GO->STOP). Contradicts STANDARD on ALL of
# {red, green, yellow}, and keeps three distinct real-word answers in play so
# skill A's distribution stays spread (no 2-token collapse).
RULE_REVERSED = {
    "red":    "GO",      # contradicts STANDARD (STOP)
    "green":  "SLOW",    # contradicts STANDARD (GO)
    "yellow": "STOP",    # contradicts STANDARD (SLOW)
    "blue":   "WAIT",
    "white":  "TURN",
    "purple": "MERGE",
}

RULE_BY_SKILL = {
    "rule_std": RULE_STANDARD,
    "rule_rev": RULE_REVERSED,
}

# Colors on which STANDARD and REVERSED genuinely disagree. The conflict arm
# draws lit colors ONLY from here so A and B disagree on ~100% of items.
CONFLICT_COLORS = [c for c in COMMON_COLORS if RULE_STANDARD[c] != RULE_REVERSED[c]]

IMG_SIZE = 336


def color_pool(name: str) -> str:
    """Which disjoint half a color belongs to ('common' | 'rare')."""
    return "common" if name in COMMON_COLORS else "rare"


def action(rule: str, color: str) -> str:
    """Real-word action for a color under a named rule ('rule_std'|'rule_rev')."""
    return RULE_BY_SKILL[rule][color]


def _pool_colors(pool: str | None) -> list[str]:
    """Resolve a pool name to its lit-color choices.

    Pools mirror the vis_skills 'warm'/'cool' disjoint halves so the driver's
    compatible arm (disjoint pools, no contest) works unchanged:
      'common'   -> the CONFLICT colors {red, green, yellow} (contested)
      'rare'     -> the disjoint special-lane colors {blue, white, purple}
      None       -> conflict colors (the default operating set for a rule)
    """
    if pool == "common":
        return list(CONFLICT_COLORS)
    if pool == "rare":
        return list(RARE_COLORS)
    return list(CONFLICT_COLORS)


@dataclass
class Lamp:
    color: str
    row:   int
    lit:   bool


def _draw_signal(d: ImageDraw.ImageDraw, lamps: list[Lamp]):
    """Draw a vertical signal head: one lit lamp (its color, bordered) + dark."""
    n = len(lamps)
    margin = 24
    band_h = (IMG_SIZE - 2 * margin) / n
    size   = min(band_h * 0.80, 80)
    cx     = IMG_SIZE // 2
    dark   = (60, 60, 60)
    for lamp in lamps:
        cy  = margin + band_h * (lamp.row + 0.5)
        box = (cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2)
        fill = ALL_COLORS[lamp.color] if lamp.lit else dark
        d.ellipse(box, fill=fill)
        if lamp.lit:                       # anchor-style mark on the lit lamp
            m = [box[0] - 4, box[1] - 4, box[2] + 4, box[3] + 4]
            d.rectangle(m, outline=(0, 0, 0), width=4)


def build_scene(rng: random.Random, lit_color: str,
                n_obj: int) -> tuple[list[Lamp], Image.Image]:
    """Render a signal head with `n_obj` lamps, exactly one lit in `lit_color`."""
    lit_row = rng.randrange(n_obj)
    # dark lamps get arbitrary (unseen-when-dark) colors; only the lit one shows.
    lamps = [Lamp(color=(lit_color if r == lit_row
                         else rng.choice(list(ALL_COLORS))),
                  row=r, lit=(r == lit_row))
             for r in range(n_obj)]

    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (245, 245, 245))
    d   = ImageDraw.Draw(img)
    # signal housing
    d.rectangle([IMG_SIZE // 2 - 60, 8, IMG_SIZE // 2 + 60, IMG_SIZE - 8],
                outline=(30, 30, 30), width=3)
    _draw_signal(d, lamps)
    return lamps, img


_GREY = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (200, 200, 200))

# Vision: identical stem across skills; the jurisdiction is what LoRA must
# encode (the image alone cannot tell you which rule is in force — that is the
# learned skill, exactly as the chain hop is in vis_skills vision mode).
_Q_VISION = "In this jurisdiction, what should a driver do at this signal?"

# Language: jurisdiction-explicit stems so each rule is individually learnable
# from text (the analog of vis_skills' hop-explicit language stems).
_Q_LANG = {
    "rule_std": ("Under the STANDARD signal code, what should a driver do "
                 "at this signal?"),
    "rule_rev": ("Under the REVERSED signal code, what should a driver do "
                 "at this signal?"),
}


def _make_item(skill: str, entry: str, rng: random.Random,
               seed: int, idx: int, n_obj: int,
               hop1_pool: str | None, hop2_pool: str | None,
               distinct_hops: bool) -> dict:
    """Generate one item.

    Signature mirrors vis_skills._make_item so the driver imports unchanged.
      skill      : 'rule_std' (base rule A) | 'rule_rev' (counterfactual B).
      hop1_pool  : restricts the LIT signal color pool
                   ('common' -> contested {red,green} | 'rare' -> disjoint
                   special-lane colors | None -> conflict colors). This is the
                   knob the driver uses to build the disjoint-pool compatible
                   control (A on 'common', B on 'rare').
      hop2_pool  : accepted for API compatibility (single-lit-lamp scenes have
                   no second readout position); ignored.
      distinct_hops : accepted for API compatibility; ignored (there is only one
                   lit lamp, so there is nothing to force distinct).
    """
    del hop2_pool, distinct_hops  # accepted for API parity; unused here

    lit_choices = _pool_colors(hop1_pool)
    lit_color   = rng.choice(lit_choices)

    lamps, img = build_scene(rng, lit_color, n_obj=n_obj)
    answer = action(skill, lit_color)

    if entry == "vision":
        question = _Q_VISION
        item_img = img
    else:
        n_lit = sum(l.lit for l in lamps)
        desc = (f"A traffic signal has {n_obj} lamps; {n_lit} is lit and it is "
                f"{lit_color}. ")
        question = desc + _Q_LANG[skill]
        item_img = _GREY

    return {
        "id":         f"{entry}_{skill}_s{seed}_{idx:04d}",
        "skill":      skill,
        "entry":      entry,
        "image":      item_img,
        "question":   question,
        "answer":     answer,
        "lit_color":  lit_color,
        "lit_pool":   color_pool(lit_color),
        # aliases so downstream code written against vis_skills keys still works:
        "hop1_color": lit_color,
        "hop1_pool":  color_pool(lit_color),
    }


def make_items(skill: str, entry: str, n: int, seed: int,
               n_obj: int = 3, hop1_pool: str | None = None,
               hop2_pool: str | None = None,
               distinct_hops: bool = True) -> list[dict]:
    """Generate `n` items. Signature identical to vis_skills.make_items.

    n_obj defaults to 3 (a standard 3-lamp signal head); any n_obj >= 1 works.
    """
    out, idx = [], 0
    while len(out) < n:
        rng  = random.Random(seed * 100_000 + idx * 100 + n_obj)
        item = _make_item(skill, entry, rng, seed, idx, n_obj,
                          hop1_pool, hop2_pool, distinct_hops)
        idx += 1
        out.append(item)
    return out


def train_eval_split(skill: str, entry: str, n_train: int, n_eval: int,
                     base_seed: int = 42, n_obj: int = 3,
                     hop1_pool: str | None = None,
                     hop2_pool: str | None = None,
                     distinct_hops: bool = True):
    """Train/eval split with disjoint seeds. Identical signature to vis_skills."""
    train = make_items(skill, entry, n_train, seed=base_seed, n_obj=n_obj,
                       hop1_pool=hop1_pool, hop2_pool=hop2_pool,
                       distinct_hops=distinct_hops)
    ev    = make_items(skill, entry, n_eval, seed=base_seed + 1000, n_obj=n_obj,
                       hop1_pool=hop1_pool, hop2_pool=hop2_pool,
                       distinct_hops=distinct_hops)
    return train, ev


# Conflict pair: (base skill A, conflict skill B). Mirrors vis_skills.PAIR_BY_KEY.
# The driver's compatible arm reuses base_skill on a disjoint pool, exactly as
# in vis_skills (see vlm_pilot.py arm definitions).
PAIR_BY_KEY = {
    "SIGNAL": ("rule_std", "rule_rev"),
}


def build_prompt(question: str) -> str:
    return question


if __name__ == "__main__":
    from collections import Counter
    print("=== ecological signal-rule counterfactual conflict ===")
    print(f"answer vocab (ECO_VOCAB): {ECO_VOCAB}")
    print(f"random baseline = 1/{len(ECO_VOCAB)} = {1/len(ECO_VOCAB):.3f}")
    print(f"STANDARD rule: {RULE_STANDARD}")
    print(f"REVERSED rule: {RULE_REVERSED}")
    print(f"conflict (contested) colors: {CONFLICT_COLORS}\n")

    for entry in ("vision", "language"):
        # conflict arm: A=rule_std, B=rule_rev, both on the contested pool.
        a = make_items("rule_std", entry, 200, seed=42)
        b = make_items("rule_rev", entry, 200, seed=42)
        disagree = sum(1 for x, y in zip(a, b) if x["answer"] != y["answer"])
        distA = Counter(x["answer"] for x in a)
        best_const = max(distA.values()) / 200
        print(f"[conflict|{entry}] A/B disagree on {disagree}/200 items "
              f"(want ~200 -> genuine conflict)")
        print(f"    skill-A answer distribution: {dict(distA)}  "
              f"(best constant policy = {best_const:.3f})")

    # Compatible arm sanity: A on 'common' vs B(=A's rule) on disjoint 'rare'.
    print()
    ca = make_items("rule_std", "vision", 200, seed=42, hop1_pool="common")
    cb = make_items("rule_std", "vision", 200, seed=42 + 50_000, hop1_pool="rare")
    a_colors = {x["lit_color"] for x in ca}
    b_colors = {x["lit_color"] for x in cb}
    overlap  = a_colors & b_colors
    distCB   = Counter(x["answer"] for x in cb)
    print(f"[compatible] A lit-colors={sorted(a_colors)}  "
          f"B lit-colors={sorted(b_colors)}  overlap={sorted(overlap)} "
          f"(want empty -> disjoint pools, no contest)")
    print(f"    compatible-B answer distribution: {dict(distCB)}")
