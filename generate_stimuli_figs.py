#!/usr/bin/env python3
"""Generate qualitative sample-stimulus figures for the paper (IJCV needs them).

fig_stimuli_entries.pdf : the controlled conflict shown through its two entry
    modalities -- a rendered SIGNAL scene (vision entry), the grey placeholder
    used for the language entry (same proposition, carried by text), and a real
    product photo (real-image colour task). Makes the construct AND the
    dataflow point concrete.
fig_real_stimuli.pdf    : the real images behind the replication -- one product
    photo per colour (colour task) and one food photo per superclass
    (object-category task), each annotated with its skill-A token.
"""
import random
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import ecological_skills as eco
import real_vqa_skills as rv
import real_multi_skills as rm

ROOT = Path(__file__).parent
OUT = ROOT / "paper_overleaf" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

TITLE_FS, LBL_FS = 10, 8


def load(p):
    return Image.open(ROOT / p).convert("RGB")


# ---------------------------------------------------------------- Figure A
def fig_entries():
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9))
    # (1) vision-borne signal scene
    rng = random.Random(7)
    _, img = eco.build_scene(rng, lit_color="red", n_obj=3)
    ax[0].imshow(img)
    ax[0].set_title("Vision entry (synthetic signal)", fontsize=TITLE_FS)
    ax[0].set_xlabel("prompt: \"what should a driver do?\"\n"
                     r"rule A: red$\rightarrow$STOP   rule B: red$\rightarrow$GO",
                     fontsize=LBL_FS)
    # (2) language-borne: grey placeholder, same proposition via text
    ax[1].imshow(eco._GREY)
    ax[1].set_title("Language entry (same rule)", fontsize=TITLE_FS)
    ax[1].set_xlabel("prompt: \"The signal is red. Under the\n"
                     "STANDARD code, what should a driver do?\"\n"
                     "image is an uninformative grey placeholder",
                     fontsize=LBL_FS)
    # (3) real product photo, colour task
    ax[2].imshow(load("real_vqa_cache/red_000.jpg"))
    ax[2].set_title("Real-image colour task", fontsize=TITLE_FS)
    ax[2].set_xlabel(r"depicted colour red $\rightarrow$ TURN (rule A)"
                     "\nreal product photo, clean background", fontsize=LBL_FS)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "fig_stimuli_entries.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_stimuli_entries.pdf")


# ---------------------------------------------------------------- Figure B
def fig_real():
    colours = ["white", "black", "blue", "brown", "red", "green"]
    food = {0: "beignets", 1: "bruschetta", 2: "chicken wings",
            3: "hamburger", 4: "prime rib", 5: "ramen"}
    fig, ax = plt.subplots(2, 6, figsize=(7.4, 2.9))
    for j, c in enumerate(colours):
        ax[0, j].imshow(load(f"real_vqa_cache/{c}_000.jpg"))
        ax[0, j].set_title(rf"{c}$\rightarrow${rv.RULE_A[c]}", fontsize=LBL_FS)
    for j, cls in enumerate(range(6)):
        ax[1, j].imshow(load(f"real_cache_food101/c{cls}_000.jpg"))
        ax[1, j].set_title(rf"{food[cls]}$\rightarrow${rm.RULE_A[cls]}",
                           fontsize=LBL_FS - 0.5)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_ylabel("colour task", fontsize=LBL_FS)
    ax[1, 0].set_ylabel("object-category task", fontsize=LBL_FS)
    fig.tight_layout()
    fig.savefig(OUT / "fig_real_stimuli.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_real_stimuli.pdf")


if __name__ == "__main__":
    fig_entries()
    fig_real()
