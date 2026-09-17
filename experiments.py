"""Experiment manifest — single source of truth for all H2-program jobs.

Every job has a canonical `job_id`. Its result is written to
    results/<job_id>.json
so the runner is idempotent: a job whose file exists is skipped. This is what
makes "resume from where it left off" automatic — the watchdog just relaunches
the runner and finished jobs cost nothing.

Experiment blocks
-----------------
exp1_locus   — rank-controlled locus grid. The core H2 test: forgetting by
               placement with trainable-param count matched across placements,
               so locus is decoupled from capacity. 5 seeds, both entries,
               both arms, all placements, param-matched rank points.
exp3_models  — same locus grid replicated across ALL VLMs (Qwen2-VL-2B/7B,
               LLaVA-1.5-7B, InternVL2) to test architecture-invariance.
               Reduced seeds (compute), keeps the capacity-matched design.

exp2 (mechanism) and exp4 (ecological) consume checkpoints/produce analyses and
are driven by separate scripts (analyze_mechanism.py, ecological_*.py); exp1
saves the adapter checkpoints they need.
"""

from __future__ import annotations
import itertools
from dataclasses import dataclass, asdict, field


# ---------------------------------------------------------------------------
# Capacity matching
# ---------------------------------------------------------------------------
# Trainable params scale ~linearly with rank for a fixed set of target modules.
# From the seed-42 run at rank 8:
#     vision    : 128 targets → 5,242,880 params  (40,960 / rank-unit)
#     projector :   2 targets →   135,168 params  ( 16,896 / rank-unit)
#     llm       : 196 targets → 9,232,384 params  (1,154,048 / rank-unit)
# To match ~5.0M trainable params across placements we pick per-placement ranks.
# We define three capacity tiers so we can show the locus effect is not a
# capacity artifact at LOW, MED, and HIGH matched budgets.
#
# params(rank) ≈ per_unit * rank  →  rank ≈ target_params / per_unit
PARAMS_PER_RANK = {"vision": 40_960, "projector": 16_896, "llm": 1_154_048}

# Rank is bounded by the target modules' dimensions; ranks beyond ~64 are both
# unstable and exceed typical hidden sizes for the small vision/projector
# modules. We therefore cap rank and treat capacity matching as "best effort
# within rank limits" — the ACHIEVED param count is recorded per job so any
# residual capacity gap is measured, not hidden. (A projector with only 2 target
# modules simply cannot reach the LLM's param budget — itself an H2-relevant
# finding: the projector is capacity-limited as a repair site.)
RANK_CAP = 64

# Three rank points shared across placements. Using the SAME rank per tier keeps
# the manipulation legible ("rank 4 / 16 / 64"); the recorded trainable_params
# then quantify how much capacity each locus actually gets at that rank, so we
# can regress forgetting on BOTH locus and realized capacity.
RANK_TIERS = {"low": 4, "med": 16, "high": 64}


def matched_ranks(tier: str) -> dict[str, int]:
    r = min(RANK_TIERS[tier], RANK_CAP)
    return {p: r for p in PARAMS_PER_RANK}


def approx_params(place: str, rank: int) -> int:
    return PARAMS_PER_RANK[place] * rank


@dataclass(frozen=True)
class Job:
    exp:    str
    model:  str
    entry:  str
    place:  str
    arm:    str
    seed:   int
    rank:   int
    tier:   str = "raw"
    save_ckpt: bool = False
    script: str = "vlm_pilot.py"      # dispatch target for the runner
    extra:  tuple = ()                 # extra CLI args (for transfer jobs)

    @property
    def job_id(self) -> str:
        return (f"{self.exp}__{self.model}__{self.entry}__{self.place}"
                f"__{self.arm}__s{self.seed}__r{self.rank}__{self.tier}")

    def to_cli(self) -> list[str]:
        if self.script == "cl_baselines.py":
            # CL-baseline jobs: --method carried in `extra`; model/entry/seed/rank.
            return [
                "--model", self.model, "--entry", self.entry,
                "--rank", str(self.rank), "--seed", str(self.seed),
                "--device", "cuda",
                "--out", f"results/{self.job_id}.json", "--out-single",
                *self.extra,
            ]
        if self.script in ("cka_drift.py","logit_lens.py","act_patch.py"):
            # CKA-drift jobs: model/entry/seed/rank only (self-contained).
            return [
                "--model", self.model, "--entry", self.entry,
                "--rank", str(self.rank), "--seed", str(self.seed),
                "--device", "cuda",
                "--out", f"results/{self.job_id}.json", "--out-single",
                *self.extra,
            ]
        if self.script == "transfer_pilot.py":
            # transfer jobs use a different flag set (e1 / repair-arm)
            return [
                "--model", self.model, "--e1", self.entry,
                "--repair-arm", self.arm, "--place", self.place,
                "--rank", str(self.rank), "--seed", str(self.seed),
                "--device", "cuda",
                "--out", f"results/{self.job_id}.json", "--out-single",
                *self.extra,
            ]
        if self.script == "cl_laro2.py":
            # Phase-2 task-free domain-incremental LARO: --place/seed/rank only;
            # domains + lr + 4bit ride in `extra`. No --entry (fixed to vision).
            return [
                "--model", self.model, "--place", self.place,
                "--rank", str(self.rank), "--seed", str(self.seed),
                "--device", "cuda",
                "--out", f"results/{self.job_id}.json", "--out-single",
                *self.extra,
            ]
        if self.script == "cl_extended.py":
            # T2/T3: --mode carried in extra; place/entry/seed/rank standard.
            return [
                "--model", self.model, "--place", self.place,
                "--entry", self.entry, "--rank", str(self.rank),
                "--seed", str(self.seed), "--device", "cuda",
                "--out", f"results/{self.job_id}.json", "--out-single",
                *self.extra,
            ]
        args = [
            "--model", self.model, "--entry", self.entry, "--place", self.place,
            "--pair", "CHAIN", "--arm", self.arm, "--seed", str(self.seed),
            "--rank", str(self.rank), "--device", "cuda",
            "--out", f"results/{self.job_id}.json", "--out-single",
        ]
        if self.save_ckpt:
            args += ["--save-ckpt",   f"ckpts/{self.job_id}",
                     "--save-ckpt-a", f"ckpts/{self.job_id}__postA"]
        args += list(self.extra)   # e.g. --load-4bit for large models (was dropped before)
        return args


ENTRIES = ["vision", "language"]
PLACES  = ["vision", "projector", "llm"]
ARMS    = ["conflict", "compatible"]

ALL_MODELS = ["qwen2vl", "qwen2vl7b", "llava15", "internvl2"]


def exp1_locus_jobs() -> list[Job]:
    """Rank-controlled locus grid on Qwen2-VL-2B. 5 seeds × 3 capacity tiers.

    Checkpoints saved for the conflict arm (needed by exp2 mechanism analysis),
    at the MED tier only, seeds 42-44, to bound disk.
    """
    jobs = []
    seeds = [42, 43, 44, 45, 46]
    for tier in RANK_TIERS:
        ranks = matched_ranks(tier)
        for entry, place, arm, seed in itertools.product(ENTRIES, PLACES, ARMS, seeds):
            save = (arm == "conflict" and tier == "med" and seed in (42, 43, 44))
            jobs.append(Job("exp1", "qwen2vl", entry, place, arm, seed,
                            rank=ranks[place], tier=tier, save_ckpt=save))
    return jobs


def exp3_models_jobs() -> list[Job]:
    """FUNNELING-BREADTH: the capacity-matched locus grid replicated across every
    working VLM, so the paper's first main result (funneling) is no longer a
    single-model (Qwen2-VL-2B) claim. 3 seeds, MED+HIGH tiers (low omitted for
    compute — the locus effect, if real, is clearest at med/high).

    Model set updated 2026-07-15: the pilot-passing families (Qwen2-VL-7B,
    Qwen2.5-VL, LLaVA-1.5, LLaVA-NeXT) plus SmolVLM (new SmolLM2-backbone family).
    Dropped internvl2 (never cleared the marker/learnability gate). Large models
    (7B+, and LLaVA-NeXT) run 4-bit via --load-4bit."""
    jobs = []
    seeds = [42, 43, 44]
    models = ["qwen2vl7b", "qwen25vl", "llava15", "llavanext"] + NEW_FAMILIES_PASSED
    LARGE = {"qwen2vl7b", "llava15", "llavanext"}   # 4-bit for the >3.5B ones
    for model in models:
        fb = ("--load-4bit",) if model in LARGE else ()
        for tier in ("med", "high"):
            ranks = matched_ranks(tier)
            for entry, place, arm, seed in itertools.product(ENTRIES, PLACES, ARMS, seeds):
                jobs.append(Job("exp3", model, entry, place, arm, seed,
                                rank=ranks[place], tier=tier, extra=fb))
    return jobs


def exp3hi_jobs() -> list[Job]:
    """FUNNELING POWER-UP (2026-07-18): the from-scratch recompute showed the
    funnel gap barely survives gating because skill A is UNDER-ACQUIRED (conflict-
    arm acc_A ~0.23-0.40, gate pass 3-8/~50) AND a harness bug dropped --load-4bit
    for large models (they OOM'd/diverged in fp16). Both fixed: to_cli now passes
    --load-4bit; launch with --epochs 12 so skill A actually learns. Re-run the
    full funnel grid at 8 seeds x 5 models x 3 loci x 2 arms x MED+HIGH so we get
    n>=5 GATED conflict cells per (model,locus). Honest binary outcome: robust
    multi-model funneling, or a documented small/model-dependent effect."""
    jobs = []
    seeds = [42, 43, 44, 45, 46]  # 5-seed mandate
    models = ["qwen2vl", "qwen2vl7b", "qwen25vl", "llava15", "llavanext", "smolvlm"]
    LARGE = {"qwen2vl7b", "llava15", "llavanext"}
    for model in models:
        fb = ("--load-4bit",) if model in LARGE else ()
        lr = ("--lr", "1e-4") if model in LARGE else ("--lr", "3e-4")
        for tier in ("med", "high"):
            ranks = matched_ranks(tier)
            for entry, place, arm, seed in itertools.product(ENTRIES, PLACES, ARMS, seeds):
                jobs.append(Job("exp3hi", model, entry, place, arm, seed,
                                rank=ranks[place], tier=tier, extra=fb+lr))
    return jobs


def exp3hi_lntail_jobs() -> list[Job]:
    """STALL RECOVERY (2026-07-20): 4 llavanext compatible-arm funnel cells hung on
    the trailing cell of their block (GPU 100% but log stale 60-110min; a fresh
    isolated shard reproduced the hang -> cell-level, not accumulation). Re-run the
    exact 4 as ISOLATED single-job shards (nothing precedes them) to test cell-level
    hang vs infra. Same job_ids/prefix as exp3hi so results merge + skip if they land."""
    specs = [
        ("vision",   "llm", 64 if False else 16, "med",  46),  # vision_llm_compat s46 r16 med
        ("language", "llm", 16, "med",  46),
        ("language", "llm", 64, "high", 45),
        ("language", "llm", 64, "high", 46),
    ]
    jobs = []
    for entry, place, rank, tier, seed in specs:
        jobs.append(Job("exp3hi", "llavanext", entry, place, "compatible", seed,
                        rank=rank, tier=tier, extra=("--load-4bit", "--lr", "1e-4")))
    return jobs


def exp3hi_q25fix_jobs() -> list[Job]:
    """AUDIT FIX (2026-07-20): the funnel health-audit found qwen25vl (a 3B model
    NOT in exp3hi's LARGE set) ran at lr 3e-4 and DIVERGED at place=llm x rank=64
    (acc_before ~0.05, 18/20 zero-acquisition) -- the SAME 3e-4 bug already fixed
    for coexQ25 and exp4mmfix. Other 3e-4 models (qwen2vl,smolvlm) tolerate it;
    qwen25vl does not. Re-run the FULL qwen25vl funnel at lr 1e-4 (clean single-lr
    funnel for the model, no mixed-lr within its analysis). Fresh exp name so it
    lands in its own prefix; merge qwen25vl from here + other 5 models from exp3hi."""
    jobs = []
    seeds = [42, 43, 44, 45, 46]
    for tier in ("med", "high"):
        ranks = matched_ranks(tier)
        for entry, place, arm, seed in itertools.product(ENTRIES, PLACES, ARMS, seeds):
            jobs.append(Job("exp3hiq25", "qwen25vl", entry, place, arm, seed,
                            rank=ranks[place], tier=tier, extra=("--lr", "1e-4")))
    return jobs


def exp4mm_lrfix_jobs() -> list[Job]:
    """AUDIT FIX (2026-07-19): the causal-repair HEADLINE (exp4mm) ran llava15 at
    transfer_pilot's default 3e-4 -> LLaVA under-recovers (llm-transfer gated 0.19)
    dragging the pooled gap, the SAME lr bug. qwen25vl was fine at 3e-4 (llm 1.00),
    so only llava15 needs re-run. place{llm,vision} x arm{transfer,within,scrambled}
    x 5 seeds @ lr 1e-4 + 4-bit, signal task. 4-bit for the 7B-class LLaVA."""
    jobs=[]
    for place in ("llm","vision"):
        for arm in ("transfer","within","scrambled"):
            for seed in (42,43,44,45,46):
                jobs.append(Job("exp4mmfix","llava15","vision",place,arm,seed,
                    rank=16,tier="ctrl",script="transfer_pilot.py",
                    extra=("--task","signal","--lr","1e-4","--load-4bit")))
    return jobs


def coexist_qwen25fix_jobs() -> list[Job]:
    """AUDIT FIX (2026-07-19): Qwen2.5-VL was the sole coexistence 'null', but the
    audit found it ran at lr 3e-4 / 5 epochs (unfixed) while its A_cued was low/
    unstable (0.25-0.73) with one seed showing partial cue-conditioning (0.73 vs
    0.66) -- the SAME under-training signature LLaVA had before its lr fix. Qwen2.5
    is a 3B model not in the LARGE(4-bit) set, so it never got the gentler lr.
    Re-run coexist at lr 1e-4, 12 epochs, 5 seeds, 3 loci -- to test if the 'null'
    is a genuine rule-collapse or (like LLaVA) an lr/epochs artifact."""
    jobs=[]
    for seed in (42,43,44,45,46):
        for place in ("vision","projector","llm"):
            jobs.append(Job("coexQ25","qwen25vl","vision",place,"conflict",seed,
                rank=16,tier=f"coexist_{place}",script="cl_extended.py",
                extra=("--mode","coexist","--lr","1e-4","--epochs","12")))
    return jobs


def xfer2x2_broad_jobs() -> list[Job]:
    """BROADEST structure-vs-token 2x2: across the strong-learner models, with the
    chain-acquisition fix (the earlier Delta signal-chain was an artifact because
    the 2-hop chain never acquired). transfer_pilot with --epochs bumped via the
    launcher and per-model lr. {chain,signal} x {nonce,real} x {transfer,within}
    x 5 seeds x {qwen2vl, qwen25vl, qwen2vl7b, llava15}. vision->language."""
    jobs=[]
    LARGE={"qwen2vl7b","llava15"}
    for model in ("qwen2vl","qwen25vl","qwen2vl7b","llava15"):
        lr="1e-4" if model in LARGE else "3e-4"
        fb=("--load-4bit",) if model in LARGE else ()
        for scene in ("chain","signal"):
            for avocab in ("nonce","real"):
                for arm in ("transfer","within"):
                    for seed in (42,43,44,45,46):
                        jobs.append(Job("x2x2b",model,"vision","llm",arm,seed,
                            rank=16,tier=f"{scene}_{avocab}",script="transfer_pilot.py",
                            extra=("--task",scene,"--answer-vocab",avocab,"--lr",lr,*fb)))
    return jobs


def coexist_llavanext_jobs() -> list[Job]:
    """Close the coexistence breadth gap: add LLaVA-NeXT (the missing 6th model),
    5 seeds x 3 loci, lr 1e-4 + 4-bit + 10 epochs (matches the clbfix large-model
    config). Makes coexistence a 6-model result."""
    jobs=[]
    for seed in (42,43,44,45,46):
        for place in ("vision","projector","llm"):
            jobs.append(Job("coexLN","llavanext","vision",place,"conflict",seed,
                rank=16,tier=f"coexist_{place}",script="cl_extended.py",
                extra=("--mode","coexist","--lr","1e-4","--epochs","10","--load-4bit")))
    return jobs


def exp3hi_llavacheck_jobs() -> list[Job]:
    """Micro-check: does the lr=1e-4 fix rescue LLaVA-1.5 acquisition (was NaN-
    diverging at 3e-4)? 2 cells: vision+llm conflict, seed 42, 12 epochs, 4-bit,
    lr 1e-4. If acc_before jumps from ~0 to >=0.75 -> LLaVA was an lr bug, include
    it in the full grid."""
    jobs=[]
    ranks=matched_ranks("med")
    for place in ("vision","llm"):
        jobs.append(Job("exp3hilv","llava15","vision",place,"conflict",42,
                        rank=ranks[place],tier="med",
                        extra=("--load-4bit","--lr","1e-4")))
    return jobs


def exp3hi_strong_jobs() -> list[Job]:
    """FUNNELING POWER-UP on the STRONG-LEARNER models only (pilot 2026-07-18
    showed Qwen family acquires 0.90-0.93 at 12 epochs; LLaVA-1.5/NeXT under-learn
    ~0.62-0.67 even fixed, so they are dropped here and covered honestly elsewhere).
    5 seeds x {qwen2vl, qwen2vl7b, qwen25vl, smolvlm} x 3 loci x 2 arms x 2 entries
    x MED+HIGH. Launch with --epochs 12. Large model (7B) uses --load-4bit."""
    jobs = []
    seeds = [42, 43, 44, 45, 46]
    models = ["qwen2vl", "qwen2vl7b", "qwen25vl", "smolvlm"]
    LARGE = {"qwen2vl7b"}
    for model in models:
        fb = ("--load-4bit",) if model in LARGE else ()
        lr = ("--lr", "1e-4") if model in LARGE else ("--lr", "3e-4")
        for tier in ("med", "high"):
            ranks = matched_ranks(tier)
            for entry, place, arm, seed in itertools.product(ENTRIES, PLACES, ARMS, seeds):
                jobs.append(Job("exp3hiS", model, entry, place, arm, seed,
                                rank=ranks[place], tier=tier, extra=fb+lr))
    return jobs


def exp3hi_pilot_jobs() -> list[Job]:
    """PILOT for exp3hi: does epochs=12 (+ the restored --load-4bit) finally get
    skill A to ACQUIRE (>=0.75) where 5-epoch runs failed (conflict-arm ~0.23-0.40)?
    One small model (qwen2vl-2B) + one large (llava15, tests the 4-bit fix), MED
    tier, both entries/loci/arms, 2 seeds. ~48 jobs, cheap. GATE: if skill-A
    acquisition jumps to ~1.0 broadly -> launch full exp3hi; if not, epochs isn't
    the fix and we don't burn the 1000+ job grid."""
    jobs = []
    for model in ("qwen2vl", "llava15"):
        fb = ("--load-4bit",) if model == "llava15" else ()
        ranks = matched_ranks("med")
        for entry, place, arm, seed in itertools.product(ENTRIES, PLACES, ARMS, (42, 43)):
            jobs.append(Job("exp3hipilot", model, entry, place, arm, seed,
                            rank=ranks[place], tier="med", extra=fb))
    return jobs


def rank_pilot_jobs() -> list[Job]:
    """CHEAP capacity-ceiling pilot before committing a full higher-rank tier.

    Question: the non-LLM placements (vision, projector) FAIL the learnability
    gate at rank 4 — do they EVER cross the floor with more capacity, or is there
    a hard ceiling (vision/projector cannot host symbolic conflict at any rank)?

    Only the failing placements at high ranks, both entries, conflict arm, 2 seeds
    — plus an LLM anchor to confirm the pipeline still behaves. ~2h on one GPU.
    If vision/projector become learnable → scale to a full higher-rank tier.
    If not → that ceiling is itself a finding; don't burn compute on the full run.
    """
    jobs = []
    seeds = [42, 43]
    pilot_ranks = [128, 256]
    for entry in ENTRIES:
        for place in ("vision", "projector"):
            for rank in pilot_ranks:
                for seed in seeds:
                    jobs.append(Job("rankpilot", "qwen2vl", entry, place,
                                    "conflict", seed, rank=rank, tier="pilot"))
    # LLM anchors (known-good) at the pilot ranks, one entry, to sanity-check.
    for rank in pilot_ranks:
        jobs.append(Job("rankpilot", "qwen2vl", "vision", "llm",
                        "conflict", 42, rank=rank, tier="pilot"))
    return jobs


def transfer_pilot_jobs() -> list[Job]:
    """Cross-modal repair-transfer pilot — the TACL load-bearing test.

    Learn+damage skill A via E1, then repair via the OTHER modality on a shared
    LLM adapter; does the E1 skill recover from an E2-only repair? (functional-
    circuit crossing). Both directions × 3 arms × 3 seeds. LLM placement, rank 16
    (the tier that reliably learns). ~18 jobs, one GPU, ~2h.

    Arms: transfer (repair via opposite modality — the test), within (same
    modality — upper bound), scrambled (opposite modality, shuffled labels —
    must NOT recover; rules out "any training helps").
    """
    jobs = []
    for e1 in ("vision", "language"):
        for arm in ("transfer", "within", "scrambled"):
            for seed in (42, 43, 44):
                jobs.append(Job("xfer", "qwen2vl", e1, "llm", arm, seed,
                                rank=16, tier="pilot",
                                script="transfer_pilot.py",
                                extra=("--task", "chain")))
    return jobs


def transfer_models_jobs() -> list[Job]:
    """Is the NO-TRANSFER result architecture-invariant? Repeat the transfer
    test across the other VLMs (chain task). Both directions × 3 arms × 2 seeds.
    Qwen-7B/LLaVA/InternVL. ~36 jobs."""
    jobs = []
    # 7B models need 24GB (fp16); run this track on g5/g6 via BIG_GPU=1 in the
    # launcher (4-bit on a 16GB T4 gave loss=nan — Turing lacks bf16). InternVL2
    # is 2B but rides the same 24GB instances. Rank 32; epochs bumped at launch
    # (WATCHDOG_EXTRA=--epochs 10) since 7B learns the 6-way task slowly.
    # 7B in fp16 DIVERGES→nan at lr 3e-4 (fp16 dynamic range too narrow for 7B
    # gradients; not a 4-bit issue — happens in plain fp16 too). Lower lr to 1e-4
    # for the large models. InternVL2-2B keeps default via its own entry.
    for model in ("qwen2vl7b", "llava15", "internvl2"):
        lr = "1e-4" if model in ("qwen2vl7b", "llava15") else "3e-4"
        for e1 in ("vision", "language"):
            for arm in ("transfer", "within", "scrambled"):
                for seed in (42, 43):
                    jobs.append(Job("xfermodels", model, e1, "llm", arm, seed,
                                    rank=32, tier="pilot",
                                    script="transfer_pilot.py",
                                    extra=("--task", "chain", "--lr", lr)))
    return jobs


def exp2_ckptgen_jobs() -> list[Job]:
    """Generate the post-A / post-B LoRA checkpoint pairs that exp2's mechanism
    analysis (subspace overlap → forgetting) consumes. The original exp1 ckpt
    jobs saved locally but never uploaded (bug, now fixed) so those adapters were
    lost to spot termination. This is a dedicated, checkpoint-uploading run.

    Conflict arm, LLM placement (the locus of interest), rank 16 (reliably
    learnable), both entries, 3 seeds → 6 checkpoint pairs. Also a few
    compatible-arm pairs as the low-overlap baseline for the correlation.
    """
    jobs = []
    for arm in ("conflict", "compatible"):
        for entry in ("vision", "language"):
            for seed in (42, 43, 44):
                jobs.append(Job("exp2gen", "qwen2vl", entry, "llm", arm, seed,
                                rank=16, tier="ckpt", save_ckpt=True))
    return jobs


def transfer_2x2_jobs() -> list[Job]:
    """THE DISENTANGLING EXPERIMENT. xfergrad refuted semantic grounding
    (arbitrary transfers as well as semantic). The nonce/no-transfer vs
    real-word/transfer difference is confounded between TOKEN-TYPE (nonce vs
    in-vocab real word) and SCENE-STRUCTURE (chain=multi-object positional 2-hop
    vs signal=single-object 1-hop). This 2×2 crosses them:

        scene-structure {chain, signal} × answer-vocab {nonce, real}

    Prediction if token-type is the driver: transfer high whenever answer-vocab
    =real (both scenes), low whenever =nonce. If scene-structure is the driver:
    transfer high for signal (both vocabs), low for chain. The off-diagonal
    cells (chain+real, signal+nonce) are the ones we don't yet have.

    transfer+within arms × 3 seeds × one direction (vision→language). 24 jobs.
    """
    jobs = []
    for scene in ("chain", "signal"):
        for avocab in ("nonce", "real"):
            for arm in ("transfer", "within"):
                for seed in (42, 43, 44, 45, 46):
                    jobs.append(Job("xfer2x2", "qwen2vl", "vision", "llm", arm,
                                    seed, rank=16, tier=f"{scene}_{avocab}",
                                    script="transfer_pilot.py",
                                    extra=("--task", scene,
                                           "--answer-vocab", avocab)))
    return jobs


def transfer_grounding_jobs() -> list[Job]:
    """THE KEY MECHANISTIC EXPERIMENT — semantic-grounding gradient.

    Preliminary data: cross-modal repair transfers on the ecological real-word
    task (+0.78) but NOT on the nonce chain (~0). Is that because the answers are
    real WORDS, or because they carry MEANING? This runs the ecological signal
    task twice: vocab-mode=semantic (words keep meaning) vs arbitrary (SAME real
    words, rebound to colors non-semantically). If transfer needs grounding,
    semantic transfers and arbitrary does not — isolating the mechanism.

    Both directions × {transfer, within} × {semantic, arbitrary} × 3 seeds = 24.
    """
    jobs = []
    for vmode in ("semantic", "arbitrary"):
        for e1 in ("vision", "language"):
            for arm in ("transfer", "within"):
                for seed in (42, 43, 44):
                    jobs.append(Job("xfergrad", "qwen2vl", e1, "llm", arm, seed,
                                    rank=16, tier=vmode,
                                    script="transfer_pilot.py",
                                    extra=("--task", "signal",
                                           "--vocab-mode", vmode)))
    return jobs


def transfer_eco_jobs() -> list[Job]:
    """Is the effect a nonce artifact? Repeat the transfer test on the ECOLOGICAL
    real-word traffic-signal conflict (Qwen2-VL-2B). Both dirs × 3 arms × 3 seeds.
    ~18 jobs."""
    jobs = []
    for e1 in ("vision", "language"):
        for arm in ("transfer", "within", "scrambled"):
            for seed in (42, 43, 44):
                jobs.append(Job("xfereco", "qwen2vl", e1, "llm", arm, seed,
                                rank=16, tier="pilot",
                                script="transfer_pilot.py",
                                extra=("--task", "signal")))
    return jobs


def exp1b_medband_jobs() -> list[Job]:
    """Exp1b FINE MED-BAND rank sweep {8,16,32} for the failing placements.

    The 128/256 rank-ceiling pilot (rank_pilot_jobs) landed in the UNSTABLE
    regime (vision 0/8 learnable) while exp1 med-tier rank 16 showed vision DOES
    learn (3/5 seeds) → learnability is NON-MONOTONIC in rank. The plan (G1b)
    calls to replace the 128/256 extremes with a fine {8,16,32} sweep for
    vision/projector to MAP the viability window precisely — the paper's
    learnability-vs-rank-vs-locus figure. LLM included as the wide-window anchor.

    vision+projector+llm × ranks {8,16,32} × both entries × conflict arm ×
    5 seeds. Pure vlm_pilot.py (validated code path, no new flags). Cheap:
    Qwen-2B, rank<=32, ~10-15min/job on g4dn.
    """
    jobs = []
    seeds = [42, 43, 44, 45, 46]
    medband = [8, 16, 32]
    for place in ("vision", "projector", "llm"):
        for rank in medband:
            for entry in ENTRIES:
                for seed in seeds:
                    jobs.append(Job("exp1b", "qwen2vl", entry, place,
                                    "conflict", seed, rank=rank,
                                    tier=f"mb{rank}"))
    return jobs


def exp2gen2_jobs() -> list[Job]:
    """Better-powered checkpoint regen for the G2 subspace-overlap test.

    The first exp2gen (rank 16) yielded only 1/6 LEARNABLE conflict checkpoints
    (conflict-arm learnability is narrow/seed-unstable at rank 16), so the
    overlap-vs-forgetting correlation was underpowered (n=1 clean conflict).
    This regenerates a larger conflict-checkpoint pool across the med-band ranks
    {8,16,32} and more seeds so that — after keeping ONLY learnable cells — we
    have ~8-10 clean conflict checkpoints for a properly powered correlation.
    A few compatible-arm pairs at rank 16 stay as the low-overlap baseline.

    save_ckpt=True → post-A/post-B adapter pairs saved with the run outputs.
    Analyze locally with analyze_mechanism.py (join learnable flag before corr).
    """
    jobs = []
    # conflict pool: both entries × med-band ranks × 6 seeds
    for entry in ENTRIES:
        for rank in (8, 16, 32):
            for seed in (42, 43, 44, 45, 46, 47):
                jobs.append(Job("exp2gen2", "qwen2vl", entry, "llm",
                                "conflict", seed, rank=rank,
                                tier=f"ckpt{rank}", save_ckpt=True))
    # compatible baseline: both entries × rank 16 × 3 seeds
    for entry in ENTRIES:
        for seed in (42, 43, 44):
            jobs.append(Job("exp2gen2", "qwen2vl", entry, "llm",
                            "compatible", seed, rank=16,
                            tier="ckpt16", save_ckpt=True))
    return jobs


def exp4_control_jobs() -> list[Job]:
    """Exp4 — the causal test of Nikankin: does cross-modal repair transfer track
    FUNCTIONAL circuit sharing (LLM backbone, shared by both modalities) vs
    PHYSICAL parameter sharing (vision encoder, disjoint across modalities)?

    Design = placement × arm, E1=vision, on the signal/real task (the regime
    where transfer WORKS, +0.79 — so a physical-control FAILURE there is the
    sharp result). Crossing:
      place=llm     — repair adapter on the SHARED backbone.        [functional]
      place=vision  — repair adapter on the vision encoder, which is
                      PHYSICALLY DISJOINT from the language pathway. [physical]
    arms: transfer (repair via language=E2), within (via vision=E1, upper bound),
      scrambled (via language, shuffled labels).

    Prediction (functional-similarity is the operative variable):
      - llm    + transfer  → RECOVERS   (cure crosses; circuits functionally one)
      - vision + transfer  → does NOT   (repair site can't be reached from the
                                          other modality → no crossing)
      - both within arms   → recover    (rules out "vision just can't be repaired")
    vision placement learns skill A at rank 16 via vision entry (exp1 gated: 3/3
    seeds acc 1.0), so the control is interpretable. 5 seeds for a tight CI on the
    llm-vs-vision transfer gap = the paper's causal figure.
    """
    jobs = []
    for place in ("llm", "vision"):
        for arm in ("transfer", "within", "scrambled"):
            for seed in (42, 43, 44, 45, 46):
                jobs.append(Job("exp4", "qwen2vl", "vision", place, arm, seed,
                                rank=16, tier="ctrl",
                                script="transfer_pilot.py",
                                extra=("--task", "signal")))
    return jobs


def realvqa_jobs() -> list[Job]:
    """Real-data counterfactual-VQA replication (the not-a-synthetic-artifact
    experiment). GQA real photos, color->action counterfactual, single-object
    1-hop (the regime that transfers). Mirrors exp4: transfer/within/scrambled
    × repair locus {llm=functional, vision=physical} × E1=vision × 3 seeds, so
    the SAME causal functional-vs-physical contrast is reproduced on real
    images. 2 loci × 3 arms × 3 seeds = 18 jobs. rank 16."""
    jobs = []
    for place in ("llm", "vision"):
        for arm in ("transfer", "within", "scrambled"):
            for seed in (42, 43, 44, 45, 46):
                jobs.append(Job("realvqa", "qwen2vl", "vision", place, arm, seed,
                                rank=16, tier="cfvqa",
                                script="transfer_pilot.py",
                                extra=("--task", "realvqa")))
    return jobs


def model_pilot_jobs() -> list[Job]:
    """PILOT-GATE for each expansion model (user directive 2026-07-04: always
    pilot small-scope before a full run). Per model: 2 jobs = {within, transfer}
    × llm × 1 seed on the signal task. Checks in one shot: (1) model loads +
    verify_markers passes on-GPU, (2) skill A is LEARNABLE (within-arm A_learned
    should be high, not GQA's 0.35), (3) recovery moves sensibly. Cheap; a bad
    marker fails loud on job 1. Green-light a model here → add it to the full
    exp4/xfer2x2/realvqa manifests."""
    jobs = []
    models = ["qwen2vl7b", "llava15", "qwen25vl", "llavanext",
              "paligemma", "idefics2"]
    # per-model lr: 7B/large models DIVERGE at 3e-4 in fp16 (the qwen2vl7b
    # 0-repair anomaly was actually lr, not a real result) → 1e-4 for large.
    LARGE = {"qwen2vl7b", "llava15", "llavanext", "idefics2"}
    for model in models:
        lr = "1e-4" if model in LARGE else "3e-4"
        for arm in ("within", "transfer"):
            jobs.append(Job("modelpilot", model, "vision", "llm", arm, 42,
                            rank=16, tier="pilot",
                            script="transfer_pilot.py",
                            extra=("--task", "signal", "--lr", lr)))
    return jobs


# Models that PASSED their pilot gate (loads + markers + learnable). Updated as
# pilots complete; the multi-model full experiments below run over this set.
# qwen2vl (2B) is the primary, always included. Others promoted after pilot.
# Pilot verdicts (RE-PILOTED 2026-07-08 with lr fix): PASSED = qwen2vl7b (lr 1e-4
# rescued it), qwen25vl, llava15, llavanext (all within A_learned>=0.89, healthy
# rec). idefics2 marginal (within 0.48 but transfer 1.0) — included as borderline.
# HELD = paligemma (load traceback). qwen2vl (2B) is the always-included primary.
PILOT_PASSED_MODELS = ["qwen2vl7b", "qwen25vl", "llava15", "llavanext"]
# datasets that passed the learnability gate (2026-07-08): the 3 new + fashion.
PILOT_PASSED_DATASETS = {"fruits", "pets", "food101"}   # real_multi_skills REAL_DS

# --- Breadth expansion (2026-07-15): NEW connector/backbone families beyond the
# Qwen(merger)+LLaVA(MLP) axis, added to broaden the architecture-invariance
# claim. Populated FROM the scan+pilot verdict (scan_markers.py -> model_pilot).
# Empty until the pilot passes them, so the expansion manifests below emit zero
# jobs until a family is promoted — nothing runs on an unverified family.
NEWFAM_4BIT = {"idefics3", "pixtral", "instructblip"}   # >3.5B new families that
# need 4-bit; SmolVLM (~2B) runs fp16, so it gets no --load-4bit flag.
def _nf4bit(model: str) -> tuple:
    return ("--load-4bit",) if model in NEWFAM_4BIT else ()

NEW_FAMILIES_PASSED: list[str] = ["smolvlm"]   # scan+pilot survivor (2026-07-15):
# SmolVLM (~2B, SmolLM2 backbone) — A_learned=1.0, clean damage->repair, fast
# enough for the full grid. Others rejected: InstructBLIP (Q-Former bottleneck,
# A_learned=0.31), Phi-3.5-V (remote-code cache-API rot), Idefics3/Pixtral
# (learn fine but 8-12B too slow for the 200-job grid on single-GPU spot).


def exp4_multimodel_jobs() -> list[Job]:
    """Full Exp4 causal functional-vs-physical test replicated across every
    pilot-passing model (multi-model core expansion). Same design as
    exp4_control_jobs but model-swept: place{llm,vision} × arm{transfer,within,
    scrambled} × 3 seeds × models. E1=vision, signal/real task."""
    jobs = []
    for model in PILOT_PASSED_MODELS:
        for place in ("llm", "vision"):
            for arm in ("transfer", "within", "scrambled"):
                for seed in (42, 43, 44):
                    jobs.append(Job("exp4mm", model, "vision", place, arm, seed,
                                    rank=16, tier="ctrl",
                                    script="transfer_pilot.py",
                                    extra=("--task", "signal")))
    return jobs


def xfer2x2_multimodel_jobs() -> list[Job]:
    """Full structure-vs-token dissociation (2x2) replicated across every
    pilot-passing model. {chain,signal} × {nonce,real} × {transfer,within} ×
    2 seeds × models, vision->language."""
    jobs = []
    for model in PILOT_PASSED_MODELS:
        for scene in ("chain", "signal"):
            for avocab in ("nonce", "real"):
                for arm in ("transfer", "within"):
                    for seed in (42, 43):
                        jobs.append(Job("xfer2x2mm", model, "vision", "llm", arm,
                                        seed, rank=16, tier=f"{scene}_{avocab}",
                                        script="transfer_pilot.py",
                                        extra=("--task", scene,
                                               "--answer-vocab", avocab)))
    return jobs


def layerloc_jobs() -> list[Job]:
    """PER-LAYER localization of conflict resolution within the backbone. Repeats
    the causal transfer test with the LLM-placement adapter restricted to a
    contiguous third of the backbone layers (early/mid/late), on the signal/real
    task. If resolution is funneled to particular layers, transfer-recovery will
    peak in one band. transfer+within arms × 3 bands × 3 seeds, qwen2vl. 18 jobs.
    Reviewers of a mech-interp VLM paper expect this layer-resolved analysis."""
    jobs = []
    for band in ("early", "mid", "late"):
        for arm in ("transfer", "within"):
            for seed in (42, 43, 44, 45, 46):
                jobs.append(Job("layerloc", "qwen2vl", "vision", "llm", arm, seed,
                                rank=16, tier=band,
                                script="transfer_pilot.py",
                                extra=("--task", "signal", "--layer-band", band)))
    return jobs


def cka_jobs() -> list[Job]:
    """Layer-wise CKA representational-drift: base vs conflict-trained model,
    per backbone layer. Both entries × 3 seeds, qwen2vl. Tests whether conflict
    training moves the BACKBONE's representations (the funneling signature).
    script=cka_drift.py (self-contained: trains its own conflict copy)."""
    jobs = []
    for entry in ("vision", "language"):
        for seed in (42, 43, 44):
            jobs.append(Job("cka", "qwen2vl", entry, "llm", "conflict", seed,
                            rank=16, tier="cka", script="cka_drift.py"))
    return jobs


def clbase_jobs() -> list[Job]:
    """Continual-learning baselines vs naive fine-tuning at matched acquisition,
    on the conflict A->B forgetting setup (qwen2vl, LLM adapter). Methods:
    naive / ewc / replay / oewc-ortho × 3 seeds, vision entry. Reports forgetting
    + BWT — the standard CL comparison reviewers expect. 12 jobs."""
    jobs = []
    for method in ("naive", "ewc", "lwf", "replay", "oewc-ortho"):
        for seed in (42, 43, 44, 45, 46):
            jobs.append(Job("clbase", "qwen2vl", "vision", "llm", "conflict",
                            seed, rank=16, tier=method,
                            script="cl_baselines.py",
                            extra=("--method", method)))
    return jobs


def newfam_pilot_jobs() -> list[Job]:
    """PILOT-GATE for the breadth-expansion families (scan-verified markers).
    Per candidate: {within, transfer} × llm × 1 seed on the signal task — checks
    load + on-GPU verify_markers + skill-A learnability in one shot. Green-light a
    family here (A_learned high) → add it to NEW_FAMILIES_PASSED and the funneling/
    causal/2x2/layerloc expansion below picks it up automatically."""
    # Survivors of the introspection scan (2026-07-15): InstructBLIP (Q-Former
    # connector) and Phi-3.5-V (Phi backbone) load with all 3 markers verified;
    # InternVL2.5 (backbone dup + loader clash) and PaliGemma (HF-gated) dropped.
    jobs = []
    candidates = ["instructblip", "phi35v"]
    LARGE = {"instructblip"}                 # 7B Vicuna -> 4-bit; Phi-3.5V ~4B fits fp16
    for model in candidates:
        lr = "1e-4" if model in LARGE else "3e-4"
        fb = ("--load-4bit",) if model in LARGE else ()
        for arm in ("within", "transfer"):
            jobs.append(Job("newfampilot", model, "vision", "llm", arm, 42,
                            rank=16, tier="pilot", script="transfer_pilot.py",
                            extra=("--task", "signal", "--lr", lr, *fb)))
    return jobs


def newfam_funnel_jobs() -> list[Job]:
    """PHASE 1a — the funneling locus grid on each NEW family (broadens the
    load-bearing main result #1 beyond Qwen2-VL-2B). Capacity-matched locus grid:
    3 places × MED+HIGH tiers × both entries × both arms × 3 seeds per model."""
    jobs = []
    seeds = [42, 43, 44]
    for model in NEW_FAMILIES_PASSED:
        for tier in ("med", "high"):
            ranks = matched_ranks(tier)
            for entry, place, arm, seed in itertools.product(ENTRIES, PLACES, ARMS, seeds):
                jobs.append(Job("newfamfunnel", model, entry, place, arm, seed,
                                rank=ranks[place], tier=tier,
                                extra=_nf4bit(model)))
    return jobs


def newfam_causal_jobs() -> list[Job]:
    """PHASE 1b — causal functional-vs-physical test on each NEW family (signal
    task). place{llm,vision} × arm{transfer,within,scrambled} × 3 seeds."""
    jobs = []
    for model in NEW_FAMILIES_PASSED:
        for place in ("llm", "vision"):
            for arm in ("transfer", "within", "scrambled"):
                for seed in (42, 43, 44):
                    jobs.append(Job("newfamexp4", model, "vision", place, arm, seed,
                                    rank=16, tier="ctrl",
                                    script="transfer_pilot.py",
                                    extra=("--task", "signal", *_nf4bit(model))))
    return jobs


def newfam_2x2_jobs() -> list[Job]:
    """PHASE 2 — structure-vs-token 2×2 on each NEW family. {chain,signal} ×
    {nonce,real} × {transfer,within} × 2 seeds, vision→language."""
    jobs = []
    for model in NEW_FAMILIES_PASSED:
        for scene in ("chain", "signal"):
            for avocab in ("nonce", "real"):
                for arm in ("transfer", "within"):
                    for seed in (42, 43):
                        jobs.append(Job("newfam2x2", model, "vision", "llm", arm,
                                        seed, rank=16, tier=f"{scene}_{avocab}",
                                        script="transfer_pilot.py",
                                        extra=("--task", scene,
                                               "--answer-vocab", avocab,
                                               *_nf4bit(model))))
    return jobs


def newfam_layerloc_jobs() -> list[Job]:
    """PHASE 3 — per-layer localization on the NEW families (depth check: is the
    mid-band peak a 28-layer Qwen artifact or general?). early/mid/late ×
    {transfer,within} × 3 seeds per model, signal task."""
    jobs = []
    for model in NEW_FAMILIES_PASSED:
        for band in ("early", "mid", "late"):
            for arm in ("transfer", "within"):
                for seed in (42, 43, 44):
                    jobs.append(Job("newfamlayerloc", model, "vision", "llm", arm,
                                    seed, rank=16, tier=band,
                                    script="transfer_pilot.py",
                                    extra=("--task", "signal", "--layer-band", band,
                                           *_nf4bit(model))))
    return jobs


def newfam_clbase_jobs() -> list[Job]:
    """PHASE 3 — CL baselines on ONE new family (breadth for the mitigation
    comparison). naive/ewc/lwf/replay/oewc-ortho × 3 seeds, first passed family."""
    jobs = []
    # SmolVLM (~2B) fits fp16, so no --load-4bit (cl_baselines.py has no such flag
    # anyway). Larger CL models would need cl_baselines.py to grow the flag first.
    for model in NEW_FAMILIES_PASSED[:1]:
        for method in ("naive", "ewc", "lwf", "replay", "oewc-ortho"):
            for seed in (42, 43, 44):
                jobs.append(Job("newfamclbase", model, "vision", "llm", "conflict",
                                seed, rank=16, tier=method,
                                script="cl_baselines.py",
                                extra=("--method", method)))
    return jobs


def clbase_locus_jobs() -> list[Job]:
    """TIER 1 (CL reframe): LOCUS-AWARE vs LOCUS-AGNOSTIC continual learning.
    Run every standard CL method at EACH locus (vision encoder / connector /
    backbone) at matched rank, on the identical A->B conflict. Standard CL treats
    the VLM as one weight blob (all these methods historically run on the backbone
    only); crossing method x locus shows that WHERE you regularize matters. The
    naive+backbone cell reproduces the existing clbase_jobs anchor. 5 methods x 3
    loci x 3 seeds = 45 (qwen2vl). analyze by (method, place) -> forgetting/BWT."""
    jobs = []
    for method in ("naive", "ewc", "lwf", "replay", "oewc-ortho"):
        for place in ("vision", "projector", "llm"):
            for seed in (42, 43, 44):
                jobs.append(Job("clbaseloc", "qwen2vl", "vision", place, "conflict",
                                seed, rank=16, tier=f"{method}_{place}",
                                script="cl_baselines.py",
                                extra=("--method", method, "--place", place)))
    return jobs


def coexist_jobs() -> list[Job]:
    """TIER 2 (CL reframe): can ONE adapter hold BOTH conflicting skills when the
    prompt carries a task cue, and is coexistence better on the backbone than on
    modality-specific loci? mode=coexist across place{vision,projector,llm} x
    3 seeds (qwen2vl). Reports acc_A_cued / acc_B_cued and wrong-cue controls."""
    jobs = []
    for place in ("vision", "projector", "llm"):
        for seed in (42, 43, 44):
            jobs.append(Job("coexist", "qwen2vl", "vision", place, "conflict",
                            seed, rank=16, tier=f"coexist_{place}",
                            script="cl_extended.py",
                            extra=("--mode", "coexist")))
    return jobs


def sequence_jobs() -> list[Job]:
    """TIER 3 (CL reframe): 5-task conflicting continual stream on one adapter;
    after each task eval ALL tasks -> forgetting curve + BWT/avg-acc. Run across
    place{vision,projector,llm} to test whether funneling holds as the stream
    grows, x 3 seeds (qwen2vl). Cued so each task is individually learnable."""
    jobs = []
    for place in ("vision", "projector", "llm"):
        for seed in (42, 43, 44):
            jobs.append(Job("sequence", "qwen2vl", "vision", place, "conflict",
                            seed, rank=16, tier=f"seq_{place}",
                            script="cl_extended.py",
                            extra=("--mode", "sequence", "--n-tasks", "5",
                                   "--n-pos", "6", "--cued")))
    return jobs


CL_BREADTH_MODELS = ["qwen25vl", "qwen2vl7b", "llava15", "smolvlm"]
CL_BREADTH_4BIT = {"qwen2vl7b", "llava15"}   # >3.5B -> 4-bit; qwen25vl(3B)/smolvlm(2B) fp16


def lacl_method_jobs() -> list[Job]:
    """EXP 2 (CL reframe): the named LOCUS-AWARE method (LACL) vs structure-
    agnostic baselines on the 5-skill conflict SEQUENCE, plus ablations. All on
    qwen2vl backbone, 3 seeds. Methods: naive, replay, lacl; ablations: lacl
    --no-cue (=plain replay behaviour w/ backbone), --no-replay (=cue-only), and
    lacl at place=vision (=wrong locus). This is the delivered method + benchmark
    that turns 'future work' into a result. Analyze by (method/ablation) ->
    avg-acc / BWT / forgetting."""
    jobs = []
    for seed in (42, 43, 44):
        # baselines + method at the backbone
        for method in ("naive", "replay", "lacl"):
            jobs.append(Job("lacl", "qwen2vl", "vision", "llm", "conflict", seed,
                            rank=16, tier=f"m_{method}", script="cl_extended.py",
                            extra=("--mode", "sequence", "--n-tasks", "5",
                                   "--n-pos", "6", "--method", method)))
        # ablations of LACL
        jobs.append(Job("lacl", "qwen2vl", "vision", "llm", "conflict", seed,
                        rank=16, tier="m_lacl_nocue", script="cl_extended.py",
                        extra=("--mode", "sequence", "--n-tasks", "5", "--n-pos", "6",
                               "--method", "lacl", "--no-cue")))
        jobs.append(Job("lacl", "qwen2vl", "vision", "llm", "conflict", seed,
                        rank=16, tier="m_lacl_norep", script="cl_extended.py",
                        extra=("--mode", "sequence", "--n-tasks", "5", "--n-pos", "6",
                               "--method", "lacl", "--no-replay")))
        # LACL at the WRONG locus (vision) -> locus ablation
        jobs.append(Job("lacl", "qwen2vl", "vision", "vision", "conflict", seed,
                        rank=16, tier="m_lacl_vision", script="cl_extended.py",
                        extra=("--mode", "sequence", "--n-tasks", "5", "--n-pos", "6",
                               "--method", "lacl")))
    return jobs


def cl_breadth_jobs() -> list[Job]:
    """EXP 1 (CL reframe): replicate the CL results on the 4 pilot-passing models
    so T1/T2/T3 are not single-model. Coexistence (the highlight) at all 3 loci,
    the 5-skill sequence (naive vs lacl) at the backbone, 3 seeds each."""
    jobs = []
    for model in CL_BREADTH_MODELS:
        fb = ("--load-4bit",) if model in CL_BREADTH_4BIT else ()
        for seed in (42, 43, 44):
            # T2 coexistence across loci (the standout result)
            for place in ("vision", "projector", "llm"):
                jobs.append(Job("clbreadth", model, "vision", place, "conflict", seed,
                                rank=16, tier=f"coexist_{place}", script="cl_extended.py",
                                extra=("--mode", "coexist", *fb)))
            # T3/method: naive vs lacl on the backbone sequence
            for method in ("naive", "lacl"):
                jobs.append(Job("clbreadth", model, "vision", "llm", "conflict", seed,
                                rank=16, tier=f"seq_{method}", script="cl_extended.py",
                                extra=("--mode", "sequence", "--n-tasks", "5",
                                       "--n-pos", "6", "--method", method, *fb)))
    return jobs


def lacl_k32_jobs() -> list[Job]:
    """Test whether a STRONGER replay budget (32 exemplars/prior task, vs the
    default 8) rescues LACL on the 5-skill sequence. At k=8 LACL forgot old tasks
    nearly as much as naive; if k=32 holds them up, LACL becomes a real method
    win (and the EWC-style side-by-side figure becomes favourable). We report
    whatever it shows. qwen2vl backbone, 3 seeds: replay(k32) and lacl(k32), with
    naive as the shared reference (already run at k-agnostic). Also a k32 replay
    baseline so the comparison is replay-budget-matched (isolating the cue)."""
    jobs = []
    for seed in (42, 43, 44, 45, 46):
        for method in ("replay", "lacl"):
            jobs.append(Job("laclk32", "qwen2vl", "vision", "llm", "conflict", seed,
                            rank=16, tier=f"m_{method}_k32", script="cl_extended.py",
                            extra=("--mode", "sequence", "--n-tasks", "5", "--n-pos", "6",
                                   "--method", method, "--replay-k", "32")))
    return jobs


def coexist_seeds45_jobs() -> list[Job]:
    """Add seeds 45,46 to the COEXISTENCE cells for ALL 5 models (3->5 seeds),
    since the effect is seed-unstable and a 5-seed mean+variance is needed for an
    honest verdict. Correct per-model lr (1e-4 for the >3.5B 4-bit models). All 3
    loci per model. Pre-committed: we report the 5-seed mean for every model we
    claim, including the fail case (qwen25vl), no seed-dropping. qwen2vl-2B is the
    prior primary; the other 4 reuse the clbfix-validated config.
    coexist-only (the decision-relevant cells; sequence jobs are separate)."""
    jobs = []
    cfg = {  # model -> (lr, 4bit?)
        "qwen2vl":  ("3e-4", False), "smolvlm": ("3e-4", False),
        "qwen25vl": ("3e-4", False), "qwen2vl7b": ("1e-4", True),
        "llava15":  ("1e-4", True),
    }
    for model, (lr, fourbit) in cfg.items():
        fb = ("--load-4bit",) if fourbit else ()
        ep = ("--epochs", "10") if fourbit else ()
        for seed in (45, 46):
            for place in ("vision", "projector", "llm"):
                jobs.append(Job("coex5", model, "vision", place, "conflict", seed,
                                rank=16, tier=f"coexist_{place}", script="cl_extended.py",
                                extra=("--mode", "coexist", "--lr", lr, *ep, *fb)))
    return jobs


def cl_breadth_fix_jobs() -> list[Job]:
    """EXP 1 FIX (2026-07-17): re-run the two models whose coexist task failed to
    LEARN in cl_breadth (qwen2vl7b A_cued~0.15, llava15 ~0.19). Diagnosis: they
    ran at lr 3e-4, but large 4-bit backbones diverge/underlearn at that rate (a
    known issue in this project) -> lower to 1e-4 and give more epochs (10), the
    settings the matrix/disentangle runs use for these models. This is a
    hyperparameter correction, NOT tuning-to-target: we re-score under the lr the
    rest of the paper already uses for these models, and report whatever comes.
    Fresh prefix so it does not overwrite the (valid) 2 passing models."""
    jobs = []
    for model in ("qwen2vl7b", "llava15"):
        for seed in (42, 43, 44):
            for place in ("vision", "projector", "llm"):
                jobs.append(Job("clbfix", model, "vision", place, "conflict", seed,
                                rank=16, tier=f"coexist_{place}", script="cl_extended.py",
                                extra=("--mode", "coexist", "--lr", "1e-4",
                                       "--epochs", "10", "--load-4bit")))
            for method in ("naive", "lacl"):
                jobs.append(Job("clbfix", model, "vision", "llm", "conflict", seed,
                                rank=16, tier=f"seq_{method}", script="cl_extended.py",
                                extra=("--mode", "sequence", "--n-tasks", "5",
                                       "--n-pos", "6", "--method", method,
                                       "--lr", "1e-4", "--epochs", "10", "--load-4bit")))
    return jobs


def clfin_jobs() -> list[Job]:
    """FINALIZE the CL-reframe tables (fp16, 5 epochs), minimal recompute — fills
    the gaps found by the 5-seed audit (2026-07-21) and adds confirming seeds:
      * coexistence: smolvlm s46 and qwen25vl s47/s48 (confirm the single fail
        case), plus the primary's vision/projector locus contrast at s45/s46 so
        the "only the backbone selects" claim is 5-seed at every locus;
      * LACL k=32 ablation: a k=32-matched NAIVE reference (s42-46) and s47/s48
        for replay & lacl, to tighten the seed-unstable method estimate;
      * logit-lens mechanism: s45/s46 both entries (-> 5 seeds), a CONSTRUCTIVE
        'where the readout forms' result to complement the subspace null."""
    jobs: list[Job] = []
    def cx(model, place, seed, lr):
        return Job("clfin", model, "vision", place, "conflict", seed, rank=16,
                   tier=f"coexist_{place}", script="cl_extended.py",
                   extra=("--mode", "coexist", "--lr", lr))
    # coexistence gaps / confirmations (fp16 models at their native 3e-4)
    jobs.append(cx("smolvlm", "llm", 46, "3e-4"))
    jobs += [cx("qwen25vl", "llm", s, "3e-4") for s in (47, 48)]
    jobs += [cx("qwen2vl", place, s, "3e-4")
             for place in ("vision", "projector") for s in (45, 46)]
    # LACL k=32 ablation (qwen2vl backbone, 5-skill sequence)
    def seq(method, seed):
        return Job("clfin", "qwen2vl", "vision", "llm", "conflict", seed, rank=16,
                   tier=f"m_{method}_k32", script="cl_extended.py",
                   extra=("--mode", "sequence", "--n-tasks", "5", "--n-pos", "6",
                          "--method", method, "--replay-k", "32"))
    jobs += [seq("naive", s) for s in (42, 43, 44, 45, 46)]
    jobs += [seq(m, s) for m in ("replay", "lacl") for s in (47, 48)]
    # logit-lens mechanism, both entries
    jobs += [Job("clfin", "qwen2vl", entry, "llm", "conflict", s, rank=16,
                 tier="lens", script="logit_lens.py")
             for entry in ("vision", "language") for s in (45, 46)]
    return jobs


def clfinb_jobs() -> list[Job]:
    """FINALIZE (4-bit, 10 epochs): the one missing large-model coexistence cell
    (LLaVA-1.5 s44) at the lr the rest of the paper uses for 4-bit backbones, so
    the large-model coexistence table is a clean 5 seeds. Launch with --epochs 10."""
    return [Job("clfinb", "llava15", "vision", "llm", "conflict", 44, rank=16,
                tier="coexist_llm", script="cl_extended.py",
                extra=("--mode", "coexist", "--lr", "1e-4", "--load-4bit"))]


def laro_jobs() -> list[Job]:
    """LARO Phase-1 (isolated per-skill slots + oracle-cue routing), fp16, 5 ep.
    The fix for LACL's shared-subspace collapse: each skill gets its own frozen
    slot on the locus, routed by the cue. Primary qwen2vl at the backbone (5
    seeds) + a wrong-locus vision ablation (3 seeds, funneling control) + smolvlm
    backbone breadth (3 seeds). naive/replay/lacl (already run) are the
    no-protection / shared-slot ablations. Launch with --epochs 5."""
    seq = ("--mode", "sequence", "--n-tasks", "5", "--n-pos", "6",
           "--method", "laro", "--lr", "3e-4")
    jobs = [Job("laro", "qwen2vl", "vision", "llm", "conflict", s, rank=16,
                tier="laro_llm", script="cl_extended.py", extra=seq)
            for s in (42, 43, 44, 45, 46)]
    jobs += [Job("laro", "qwen2vl", "vision", "vision", "conflict", s, rank=16,
                 tier="laro_vision", script="cl_extended.py", extra=seq)
             for s in (42, 43, 44)]
    jobs += [Job("laro", "smolvlm", "vision", "llm", "conflict", s, rank=16,
                 tier="laro_llm", script="cl_extended.py", extra=seq)
             for s in (42, 43, 44)]
    return jobs


def larob_jobs() -> list[Job]:
    """LARO Phase-1 breadth on 4-bit backbones (qwen2vl7b, llava15) at the lr the
    paper uses for these models. Launch with --epochs 10."""
    seq = ("--mode", "sequence", "--n-tasks", "5", "--n-pos", "6",
           "--method", "laro", "--lr", "1e-4", "--load-4bit")
    return [Job("larob", model, "vision", "llm", "conflict", s, rank=16,
                tier="laro_llm", script="cl_extended.py", extra=seq)
            for model in ("qwen2vl7b", "llava15") for s in (42, 43, 44)]


def laro2_jobs() -> list[Job]:
    """LARO Phase-2 (task-free, domain-incremental): fruits -> pets -> food101,
    one isolated backbone slot per domain, routed at inference by nearest-centroid
    over base-model hidden states (NO task-ID). qwen2vl, 5 seeds. Reports routing
    accuracy (early vs late backbone layer), task-free vs oracle avg-acc, and BWT.
    The oracle-routed laro (Phase 1) and shared-adapter LACL/naive are ablations.
    Launch with --epochs 5."""
    return [Job("laro2", "qwen2vl", "vision", "llm", "conflict", s, rank=16,
                tier="taskfree", script="cl_laro2.py",
                extra=("--domains", "fruits,pets,food101", "--lr", "3e-4"))
            for s in (42, 43, 44, 45, 46)]


def _l2job(exp, model, method, seed, fourbit):
    lr = "1e-4" if fourbit else "3e-4"
    extra = ["--domains", "fruits,pets,food101", "--method", method, "--lr", lr]
    if method == "replay":
        extra += ["--replay-k", "8"]
    if fourbit:
        extra += ["--load-4bit"]
    return Job(exp, model, "vision", "llm", "conflict", seed, rank=16,
               tier=method, script="cl_laro2.py", extra=tuple(extra))


def laro2_night_jobs() -> list[Job]:
    """OVERNIGHT Phase-2 breadth (fp16, 5 epochs): task-free domain-incremental
    LARO across models + same-stream baselines (naive/replay) for a fair table.
    laro: qwen2vl s47/48 (extend), smolvlm & qwen25vl s42-46; naive+replay:
    {qwen2vl,smolvlm,qwen25vl} s42-44. Launch with --epochs 5."""
    jobs = [_l2job("laro2n", "qwen2vl", "laro", s, False) for s in (47, 48)]
    for m in ("smolvlm", "qwen25vl"):
        jobs += [_l2job("laro2n", m, "laro", s, False) for s in (42, 43, 44, 45, 46)]
    for m in ("qwen2vl", "smolvlm", "qwen25vl"):
        for s in (42, 43, 44):
            jobs.append(_l2job("laro2n", m, "naive", s, False))
            jobs.append(_l2job("laro2n", m, "replay", s, False))
    return jobs


def laro2_nightb_jobs() -> list[Job]:
    """OVERNIGHT Phase-2 breadth on 4-bit backbones (10 epochs): laro on
    qwen2vl7b/llava15 s42-44 + naive baseline s42-43. Launch with --epochs 10."""
    jobs = []
    for m in ("qwen2vl7b", "llava15"):
        jobs += [_l2job("laro2nb", m, "laro", s, True) for s in (42, 43, 44)]
        jobs += [_l2job("laro2nb", m, "naive", s, True) for s in (42, 43)]
    return jobs


def laro2_router_jobs() -> list[Job]:
    """Phase-2 ROUTER ablation (fp16, 5 epochs): re-run task-free LARO on the same
    fruits->pets->food101 stream with upgraded routers (probe = learned logistic
    reg over multi-layer reps; confidence = pick most-confident slot) vs the
    centroid baseline already collected. qwen2vl/smolvlm/qwen25vl, 3 seeds each.
    Tests whether a better router closes the oracle-minus-taskfree gap. Launch
    with --epochs 5."""
    jobs = []
    for router in ("probe", "confidence"):
        for m in ("qwen2vl", "smolvlm", "qwen25vl"):
            for s in (42, 43, 44):
                jobs.append(Job("laro2r", m, "vision", "llm", "conflict", s, rank=16,
                                tier=f"router_{router}", script="cl_laro2.py",
                                extra=("--domains", "fruits,pets,food101",
                                       "--method", "laro", "--lr", "3e-4",
                                       "--router", router)))
    return jobs


def _cs_p1(model, seed, place="llm", K=0, fourbit=False):
    """clean-sweep Phase-1 LARO job (cl_extended sequence, method laro)."""
    lr = "1e-4" if fourbit else "3e-4"
    extra = ["--mode", "sequence", "--n-tasks", "5", "--n-pos", "6",
             "--method", "laro", "--lr", lr]
    if K:
        extra += ["--n-slots", str(K)]
    if fourbit:
        extra += ["--load-4bit"]
    tier = f"p1K{K}" if K else f"p1laro_{place}"
    exp = "clean4b" if fourbit else "cleanfp"
    return Job(exp, model, "vision", place, "conflict", seed, rank=16, tier=tier,
               script="cl_extended.py", extra=tuple(extra))


def _cs_p2(model, seed, method="laro", router="probe",
           domains="fruits,pets,food101", rank=16, fourbit=False):
    """clean-sweep Phase-2 task-free LARO job (cl_laro2)."""
    lr = "1e-4" if fourbit else "3e-4"
    extra = ["--domains", domains, "--method", method, "--lr", lr, "--router", router]
    if method == "replay":
        extra += ["--replay-k", "8"]
    if fourbit:
        extra += ["--load-4bit"]
    hard = "h" if domains.count(",") >= 3 else ""
    tier = f"p2{hard}_{method}_{router}"
    exp = "clean4b" if fourbit else "cleanfp"
    return Job(exp, model, "vision", "llm", "conflict", seed, rank=rank, tier=tier,
               script="cl_laro2.py", extra=tuple(extra))


def cleanfp_jobs() -> list[Job]:
    """CLEAN SWEEP (fp16, 5 epochs): P1 5-seed extension + bounded-slot ablation
    + P2 probe-router 5-seed + P2 baseline backfill + P2 harder 4-domain stream."""
    j = []
    for s in (45, 46):                                   # P1 -> 5 seeds
        j.append(_cs_p1("smolvlm", s, "llm"))
        j.append(_cs_p1("qwen2vl", s, "vision"))
    for K in (1, 2, 3):                                  # P1 bounded-slot curve
        for s in (42, 43, 44, 45, 46):
            j.append(_cs_p1("qwen2vl", s, "llm", K=K))
    for m in ("qwen2vl", "smolvlm", "qwen25vl"):         # P2 probe router -> 5 seeds
        for s in (45, 46):
            j.append(_cs_p2(m, s, method="laro", router="probe"))
    for meth in ("naive", "replay"):                     # P2 backfill qwen25vl baselines
        for s in (42, 43, 44):
            j.append(_cs_p2("qwen25vl", s, method=meth, router="probe"))
    for m in ("qwen2vl", "smolvlm", "qwen25vl"):         # P2 harder 4-domain, rank 8
        for meth in ("laro", "naive", "replay"):
            for s in (42, 43):
                j.append(_cs_p2(m, s, method=meth, router="probe",
                                domains="fruits,pets,food101,cars", rank=8))
    return j


def clean4b_jobs() -> list[Job]:
    """CLEAN SWEEP (4-bit, 10 epochs): P1 5-seed extension (7B/LLaVA) + P2 probe
    router + LLaVA baseline backfill + P2 harder 4-domain stream."""
    j = []
    for s in (45, 46):
        j.append(_cs_p1("qwen2vl7b", s, "llm", fourbit=True))
        j.append(_cs_p1("llava15", s, "llm", fourbit=True))
    for m in ("qwen2vl7b", "llava15"):                   # P2 probe router (4-bit)
        for s in (42, 43, 44):
            j.append(_cs_p2(m, s, method="laro", router="probe", fourbit=True))
    for s in (42, 43, 44):                               # backfill LLaVA naive baseline
        j.append(_cs_p2("llava15", s, method="naive", router="probe", fourbit=True))
    for m in ("qwen2vl7b", "llava15"):                   # P2 harder 4-domain, rank 8
        for meth in ("laro", "naive"):
            for s in (42, 43):
                j.append(_cs_p2(m, s, method=meth, router="probe",
                                domains="fruits,pets,food101,cars", rank=8, fourbit=True))
    return j


def logitlens_jobs() -> list[Job]:
    """Logit-lens: per-layer answer-token decodability in the conflict-trained
    model — where the resolved readout forms. Both entries × 3 seeds, qwen2vl."""
    jobs = []
    for entry in ("vision", "language"):
        for seed in (42, 43, 44):
            jobs.append(Job("logitlens", "qwen2vl", entry, "llm", "conflict",
                            seed, rank=16, tier="ll", script="logit_lens.py"))
    return jobs


def actpatch_jobs() -> list[Job]:
    """Activation patching (causal tracing): per-layer restoration of the answer
    logit-diff when patching clean states into a corrupted run. Localizes where
    the answer is causally computed. Both entries × 3 seeds, qwen2vl."""
    jobs = []
    for entry in ("vision", "language"):
        for seed in (42, 43, 44):
            jobs.append(Job("actpatch", "qwen2vl", entry, "llm", "conflict",
                            seed, rank=16, tier="ap", script="act_patch.py"))
    return jobs


def dspilot_jobs() -> list[Job]:
    """Dataset PILOT-GATE for the 2x expansion: does the new real-image dataset
    (selected by env REAL_DS, matching the instance's EXTRA_ENV) load on-GPU and
    LEARN skill A? within+transfer × 1 seed = 2 jobs, realmulti task on qwen2vl.
    Launch one run per dataset (distinct prefix + EXTRA_ENV=REAL_DS=<ds>), so the
    cache the job builds matches the jobs emitted. Green-light passers → battery."""
    import os as _o
    ds = _o.environ.get("REAL_DS", "fruits")
    return [Job("dspilot", "qwen2vl", "vision", "llm", arm, 42, rank=16,
                tier=ds, script="transfer_pilot.py", extra=("--task", "realmulti"))
            for arm in ("within", "transfer")]


def matrix_jobs() -> list[Job]:
    """THE 2x BREADTH DELIVERABLE: causal functional-vs-physical battery across
    the model × dataset matrix. Dataset selected per-run via env REAL_DS (the
    realmulti task reads it); this manifest sweeps MODELS × the causal design.
    place{llm,vision} × arm{transfer,within,scrambled} × 3 seeds × models on the
    realmulti (real-image) task. Launch one run per dataset (distinct prefix +
    EXTRA_ENV=REAL_DS=<ds>), block-sharded per model. qwen2vl-2B primary is
    included alongside the pilot-passers for a full row."""
    import os as _o
    ds = _o.environ.get("REAL_DS", "fruits")
    models = ["qwen2vl"] + PILOT_PASSED_MODELS
    LARGE = {"qwen2vl7b", "llava15", "llavanext", "idefics2"}
    jobs = []
    for model in models:
        lr = "1e-4" if model in LARGE else "3e-4"
        for place in ("llm", "vision"):
            for arm in ("transfer", "within", "scrambled"):
                for seed in (42, 43, 44, 45, 46):
                    jobs.append(Job("matrix", model, "vision", place, arm, seed,
                                    rank=16, tier=ds, script="transfer_pilot.py",
                                    extra=("--task", "realmulti", "--lr", lr)))
    return jobs


def exp4_visscram_jobs() -> list[Job]:
    """PAPER GAP tab:causal — the vision x SCRAMBLED cell, never run.

    exp4_control_jobs() crossed place{llm,vision} x arm{transfer,within,scrambled}
    but the vision/scrambled cell has no result on disk, so the headline causal
    table carries a '---' there. This completes the 2x3 design: the physical-locus
    scrambled control tells us whether the vision encoder's LOW transfer (+0.213)
    is already at its own scrambled floor, or sits above it. Same config as exp4
    (qwen2vl, signal task, rank 16, 5 seeds, E1=vision) so the cell is directly
    comparable to the five cells already in the table."""
    return [Job("exp4vs", "qwen2vl", "vision", "vision", "scrambled", seed,
                rank=16, tier="ctrl", script="transfer_pilot.py",
                extra=("--task", "signal"))
            for seed in (42, 43, 44, 45, 46)]


def taskfree_backfill_jobs() -> list[Job]:
    """PAPER GAP tab:taskfree + tab:taskfreehard — missing baseline cells.

    Both task-free tables have '---' where a shared-adapter baseline was never
    run. Uses the SAME clean-sweep settings as the cells already in the tables
    (probe router, 4-bit + lr 1e-4 for the large backbones), so the new cells are
    comparable rather than a different regime:
      tab:taskfree     (3-domain, rank 16): qwen2vl7b naive+replay, llava15 replay
      tab:taskfreehard (4-domain, rank 8):  qwen2vl7b replay, llava15 replay
    Launch with --epochs 10 (the 4-bit clean-sweep setting)."""
    j = []
    for s in (42, 43, 44):                                # 3-domain backfill
        j.append(_cs_p2("qwen2vl7b", s, method="naive", router="probe", fourbit=True))
        j.append(_cs_p2("qwen2vl7b", s, method="replay", router="probe", fourbit=True))
        j.append(_cs_p2("llava15", s, method="replay", router="probe", fourbit=True))
    for m in ("qwen2vl7b", "llava15"):                    # 4-domain harder backfill
        for s in (42, 43):
            j.append(_cs_p2(m, s, method="replay", router="probe",
                            domains="fruits,pets,food101,cars", rank=8, fourbit=True))
    return j


def _conn_job(model, arm, seed, place="projector", e1="vision"):
    """Connector/encoder control job for the scale-ladder rows (4-bit large models)."""
    return Job("scaleconn", model, e1, place, arm, seed, rank=16, tier="conn",
               script="transfer_pilot.py",
               extra=("--task", "signal", "--lr", "1e-4", "--load-4bit"))


def scale_connector_jobs() -> list[Job]:
    """PAPER GAP tab:reframe — the connector column for the >13B ladder rows.

    tab:reframe reports a connector (projector) transfer value and an enc/conn
    within-control for the 2B/7B/real rows, but '---' for LLaVA-1.5-13B,
    LLaVA-NeXT-13B and Qwen2.5-VL-32B: the connector leg was only ever run on the
    smaller settings. Filling it makes the modality-specific column complete
    across the whole 2B->32B ladder, which is what licenses the row-wise claim
    that backbone transfer beats BOTH modality-specific loci at every scale.

    Per row: projector x {transfer, within}, 3 seeds (hardware-bound, matching the
    ladder's existing 3-4 seed rows). NOTE Qwen2.5-32B 4-bit does NOT fit on a
    24GB A10G -- launch that model on g6e.xlarge (L40S 48GB); the 13B models fit
    on g5.xlarge 4-bit. Launch with --epochs 5."""
    j = []
    for model in ("llava15-13b", "llavanext-13b", "qwen25vl-32b"):
        for arm in ("transfer", "within"):
            for seed in (42, 43, 44):
                j.append(_conn_job(model, arm, seed))
    return j


def matched_budget_jobs() -> list[Job]:
    """PARAMETER-MATCHED baselines for tab:taskfreehard (closes a real confound).

    As run, the capacity-stress comparison is NOT parameter-matched and the
    mismatch favours LARO: LARO holds K=4 rank-8 slots (~4x the adapter params)
    against a single rank-8 baseline adapter. On three families a baseline still
    beat LARO despite that handicap, which makes the honest question "does the
    baseline win by MORE once budgets are equal?" -- a reviewer will ask it, and
    right now we cannot answer.

    Fix: give the shared-adapter baselines rank 32 (= 4 slots x rank 8, matching
    LARO's total trainable adapter parameters) on the SAME harder four-domain
    stream, so the only remaining difference is isolated-vs-shared placement
    rather than capacity. Also re-runs LARO at K=4/rank-8 under identical
    conditions as the in-grid anchor, so the comparison never crosses runs.

    3 seeds x 5 models x {naive-r32, replay-r32, laro-r8} on fruits,pets,food101,cars.
    Launch fp16 models with --epochs 5 and 4-bit models with --epochs 10 (the
    per-family settings the rest of the sweep uses).
    """
    HARD = "fruits,pets,food101,cars"
    FOURBIT = {"qwen2vl7b", "llava15"}
    j = []
    for model in ("qwen2vl", "qwen25vl", "smolvlm", "qwen2vl7b", "llava15"):
        fb = model in FOURBIT
        for seed in (42, 43, 44):
            # budget-matched shared-adapter baselines: rank 32 == 4 slots x rank 8
            for meth in ("naive", "replay"):
                j.append(_cs_p2(model, seed, method=meth, router="probe",
                                domains=HARD, rank=32, fourbit=fb))
            # in-grid LARO anchor at its own K=4 x rank-8 budget
            j.append(_cs_p2(model, seed, method="laro", router="probe",
                            domains=HARD, rank=8, fourbit=fb))
    return j


def tfprobe_jobs() -> list[Job]:
    """PAPER FIX tab:taskfree — the 4 missing PROBE-router baseline cells.

    Verification (2026-07-28, VERIFICATION_REPORT.md) found tab:taskfree mixes
    router provenances: qwen25vl / llava15 / qwen2vl7b cells come from the
    probe-router family (p2_*_probe) that the caption advertises, but the
    qwen2vl and smolvlm naive/replay cells come from `laro2n`, which used the
    DEFAULT centroid router -- no probe-router baseline was ever run for those
    two models. Presenting centroid numbers in a probe-router table is a
    provenance error, and the router is exactly the variable that table is
    about.

    This runs the missing cells at the same settings as the probe cells already
    in the table (3-domain stream, rank 16, fp16 lr 3e-4, probe router, 3 seeds):
    {qwen2vl, smolvlm} x {naive, replay} x 3 seeds = 12 jobs. Also re-runs
    smolvlm LARO, whose reported 0.874 matches neither family on disk. Launch
    with --epochs 5."""
    j = []
    for model in ("qwen2vl", "smolvlm"):
        for meth in ("naive", "replay"):
            for s in (42, 43, 44):
                j.append(_cs_p2(model, s, method=meth, router="probe"))
    for s in (42, 43, 44):                       # re-derive smolvlm LARO
        j.append(_cs_p2("smolvlm", s, method="laro", router="probe"))
    return j


def failfix_jobs() -> list[Job]:
    """PAPER FIX — re-run the cells the paper currently reports as FAILURES, at
    the acquisition settings the rest of the project uses.

    Every "failure" in this paper that we have root-caused so far turned out to be
    our own configuration, not a property of the model (LLaVA in tab:arch and
    Qwen2.5-VL in tab:coexist were both stale-learning-rate artifacts). The
    remaining gate failures share a diagnosable cause: they ran at **5 epochs**,
    while the funnel grid that acquires these same loci reliably uses **12**. At 12
    epochs the vision/connector loci reach acc_A 0.86-0.90; at 5 they sit at
    0.63-0.72, i.e. below our 0.80 gate. So the gate failure is under-training.

    Cells re-run here (all at epochs 12, per-model lr):
      F1  llavanext x food101, full causal design  -> tab:matrix gated-out cell
      F4  qwen2vl real-photo connector + encoder-within -> tab:reframe "---" cells
      F2/F3 llava15/pets and llavanext/fruits, the two "no effect" daggers, to
            establish whether the null survives proper acquisition
    Launch with --epochs 12."""
    j = []
    # F1 + F2 + F3: real-image matrix cells (task realmulti, dataset via REAL_DS)
    import os as _o
    ds = _o.environ.get("REAL_DS", "food101")
    MODEL_FOR_DS = {"food101": ["llavanext", "llava15"],
                    "pets": ["llava15"], "fruits": ["llavanext"]}
    for model in MODEL_FOR_DS.get(ds, []):
        for place in ("llm", "vision"):
            for arm in ("transfer", "within", "scrambled"):
                for seed in (42, 43, 44, 45, 46):
                    j.append(Job("failfix", model, "vision", place, arm, seed,
                                 rank=16, tier=ds, script="transfer_pilot.py",
                                 extra=("--task", "realmulti", "--lr", "1e-4")))
    # F4: 2B real-photo connector transfer + encoder within (realvqa task)
    if ds == "food101":          # attach once, not per dataset
        for place, arm in (("projector", "transfer"), ("vision", "within"),
                           ("projector", "within")):
            for seed in (42, 43, 44, 45, 46):
                j.append(Job("failfix", "qwen2vl", "vision", place, arm, seed,
                             rank=16, tier="realvqa", script="transfer_pilot.py",
                             extra=("--task", "realvqa", "--lr", "3e-4")))
    return j


def realcap_jobs() -> list[Job]:
    """PAPER FIX tab:reframe — the two 2B real-photo cells reported as "---".

    Those cells (connector cross-modal transfer, and the encoder within-arm) are
    empty because no seed clears the 0.80 learnability gate: skill A reaches only
    acc_A 0.67-0.73 there. Two causes were already ruled out by re-running: it is
    not the learning rate, and it is not epochs (5 -> 12 moved acc_A 0.59 -> 0.67
    at the encoder and 0.70 -> 0.73 at the connector, not enough).

    The untried lever is CAPACITY, and it is the obvious one for these two loci
    specifically. At rank 16 the adapter budget is wildly unequal across loci
    because the module counts differ: the backbone gets ~18.5M trainable
    parameters, the vision encoder 0.66M, and the connector just 0.27M, a 68x
    disadvantage. A locus can fail to acquire a skill simply for want of
    parameters, which is a capacity artifact, not evidence that the locus cannot
    host the skill. Rank 64 quadruples both (encoder 2.62M, connector 1.08M).

    So: rerun the full 2B real-photo design at rank 64 and 12 epochs, both
    modality-specific loci, all three arms, 5 seeds. If acc_A now clears the gate
    the two cells become reportable; if it still does not at 4x capacity and 2.4x
    epochs, that is a substantive negative about these loci on natural images
    rather than an unexplained blank, and we say so with the evidence.
    """
    j = []
    for place in ("vision", "projector"):
        for arm in ("transfer", "within", "scrambled"):
            for seed in (42, 43, 44, 45, 46):
                j.append(Job("realcap", "qwen2vl", "vision", place, arm, seed,
                             rank=64, tier="realvqa_r64",
                             script="transfer_pilot.py",
                             extra=("--task", "realvqa", "--lr", "3e-4")))
    return j


def realcap2_jobs() -> list[Job]:
    """PAPER FIX tab:reframe (attempt 4) — the lr x rank interaction we had missed.

    The two dashed 2B real-photo cells have now been run four times and never
    clear the 0.80 learnability gate. We had reported learning rate as excluded,
    but auditing the ledger shows EVERY attempt used lr 3e-4:
        (rank 16, 3e-4, 5 ep)  (rank 16, 3e-4, 12 ep)  (rank 64, 3e-4, 12 ep)
    That matters because the rank-64 attempt made the encoder markedly WORSE
    (acc_A 0.65 -> 0.34, near the 1/6 chance floor). A larger adapter collapsing
    at a fixed learning rate is the textbook signature of the step size being too
    large for the enlarged parameterization, which means our capacity test was
    confounded with lr: we cannot tell whether rank 64 failed for want of a
    smaller step. lr 1e-4 is the value this project already established for
    larger effective updates elsewhere, and it has never been tried at these two
    loci on this task.

    So: rerun both modality-specific loci on the real-photo task at lr 1e-4,
    crossing rank {16, 64} so the lr and capacity axes are finally separated,
    12 epochs, 3 arms, 5 seeds. 60 jobs. If a cell clears the gate, the dashes
    become numbers; if neither does at either rank under a corrected step size,
    the negative is then genuinely well-supported across lr, epochs and capacity,
    and we report it as such rather than leaving an untested confound behind it.
    """
    j = []
    for rank in (16, 64):
        for place in ("vision", "projector"):
            for arm in ("transfer", "within", "scrambled"):
                for seed in (42, 43, 44, 45, 46):
                    j.append(Job("realcap2", "qwen2vl", "vision", place, arm, seed,
                                 rank=rank, tier=f"realvqa_lr1e4_r{rank}",
                                 script="transfer_pilot.py",
                                 extra=("--task", "realvqa", "--lr", "1e-4")))
    return j


def all_jobs() -> list[Job]:
    return exp1_locus_jobs() + exp3_models_jobs()


def jobs_for(exp: str) -> list[Job]:
    return {"exp1":       exp1_locus_jobs(),
            "exp3hi":     exp3hi_jobs(),
            "exp3hipilot": exp3hi_pilot_jobs(),
            "exp3hiS":    exp3hi_strong_jobs(),
            "exp3hilv":   exp3hi_llavacheck_jobs(),
            "exp3hiq25":  exp3hi_q25fix_jobs(),
            "exp3hilntail": exp3hi_lntail_jobs(),
            "x2x2b":      xfer2x2_broad_jobs(),
            "coexLN":     coexist_llavanext_jobs(),
            "coexQ25":    coexist_qwen25fix_jobs(),
            "exp4mmfix":  exp4mm_lrfix_jobs(),
            "exp3":       exp3_models_jobs(),
            "rankpilot":  rank_pilot_jobs(),
            "xfer":       transfer_pilot_jobs(),
            "xfermodels": transfer_models_jobs(),
            "xfereco":    transfer_eco_jobs(),
            "xfergrad":   transfer_grounding_jobs(),
            "exp2gen":    exp2_ckptgen_jobs(),
            "exp2gen2":   exp2gen2_jobs(),
            "exp1b":      exp1b_medband_jobs(),
            "exp4":       exp4_control_jobs(),
            "realvqa":    realvqa_jobs(),
            "modelpilot": model_pilot_jobs(),
            "exp4mm":     exp4_multimodel_jobs(),
            "xfer2x2mm":  xfer2x2_multimodel_jobs(),
            "layerloc":   layerloc_jobs(),
            "cka":        cka_jobs(),
            "clbase":     clbase_jobs(),
            "dspilot":    dspilot_jobs(),
            "matrix":     matrix_jobs(),
            "logitlens":  logitlens_jobs(),
            "actpatch":   actpatch_jobs(),
            "xfer2x2":    transfer_2x2_jobs(),
            "newfampilot":    newfam_pilot_jobs(),
            "newfamfunnel":   newfam_funnel_jobs(),
            "newfamexp4":     newfam_causal_jobs(),
            "newfam2x2":      newfam_2x2_jobs(),
            "newfamlayerloc": newfam_layerloc_jobs(),
            "newfamclbase":   newfam_clbase_jobs(),
            "clbaseloc":      clbase_locus_jobs(),
            "coexist":        coexist_jobs(),
            "sequence":       sequence_jobs(),
            "lacl":           lacl_method_jobs(),
            "clbreadth":      cl_breadth_jobs(),
            "clbfix":         cl_breadth_fix_jobs(),
            "coex5":          coexist_seeds45_jobs(),
            "laclk32":        lacl_k32_jobs(),
            "clfin":          clfin_jobs(),
            "clfinb":         clfinb_jobs(),
            "laro":           laro_jobs(),
            "larob":          larob_jobs(),
            "laro2":          laro2_jobs(),
            "laro2n":         laro2_night_jobs(),
            "laro2nb":        laro2_nightb_jobs(),
            "laro2r":         laro2_router_jobs(),
            "cleanfp":        cleanfp_jobs(),
            "clean4b":        clean4b_jobs(),
            "exp4vs":         exp4_visscram_jobs(),
            "tfbackfill":     taskfree_backfill_jobs(),
            "scaleconn":      scale_connector_jobs(),
            "matchbudget":    matched_budget_jobs(),
            "tfprobe":        tfprobe_jobs(),
            "failfix":        failfix_jobs(),
            "realcap":        realcap_jobs(),
            "realcap2":       realcap2_jobs(),
            "all":        all_jobs()}[exp]


if __name__ == "__main__":
    import json, sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    js = jobs_for(which)
    print(f"=== {which}: {len(js)} jobs ===")
    for tier in RANK_TIERS:
        r = RANK_TIERS[tier]
        params = {p: f"{approx_params(p, r)/1e6:.2f}M" for p in PARAMS_PER_RANK}
        print(f"  tier {tier}: rank {r} → realized params {params}")
    by_exp = {}
    by_model = {}
    for j in js:
        by_exp[j.exp] = by_exp.get(j.exp, 0) + 1
        by_model[j.model] = by_model.get(j.model, 0) + 1
    print("  by exp:  ", by_exp)
    print("  by model:", by_model)
    if "--list" in sys.argv:
        for j in js:
            print("   ", j.job_id)
