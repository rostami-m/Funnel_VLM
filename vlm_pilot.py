"""Phase 0 pilot — 2-hop chain conflict design.

Conflict structure (mirrors LLM paper pair A, mean forgetting 0.84):
  Skill chain_1: same nonce mapping, reads hop-1 object  → ZORF or MEPT
  Skill chain_2: same nonce mapping, reads hop-2 object  → ZORF or MEPT
  Identical question; nonce vocab is SHARED (reinforced by both), only the
  positional readout conflicts. Produces GRADED forgetting, not total inversion.

Compatible control: same chain_1 skill, hop-1 colors from disjoint cool pool.

Gate G0:
  (a) conflict arm forgets (>20pp) while compatible stays near 0
  (b) forgetting differs by placement or entry modality
"""

from __future__ import annotations
import argparse, json, os, re, time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from collections import Counter

from vis_skills import (PAIR_BY_KEY, NONCE_VOCAB,
                        build_prompt, train_eval_split, make_items,
                        color_pool)

try:
    from peft import LoraConfig, get_peft_model
except ImportError:
    raise SystemExit("peft required: pip install peft")

RESULTS_DIR = Path(__file__).parent / "results"

# ---------------------------------------------------------------------------
# Model registry  (module markers verified against Qwen2-VL-2B-Instruct)
# ---------------------------------------------------------------------------
MODELS: dict[str, dict] = {
    "qwen2vl": {
        "hf":               "Qwen/Qwen2-VL-2B-Instruct",
        "kind":             "qwen2vl",
        "vision_marker":    "model.visual.blocks",
        "projector_marker": "model.visual.merger",
        "llm_marker":       "model.language_model.layers",
        "vision_proj":      ["qkv", "proj", "fc1", "fc2"],
        "projector_proj":   [],   # merger MLP: take all Linears
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    },
    "qwen2vl7b": {
        "hf":               "Qwen/Qwen2-VL-7B-Instruct",
        "kind":             "qwen2vl",
        "vision_marker":    "model.visual.blocks",
        "projector_marker": "model.visual.merger",
        "llm_marker":       "model.language_model.layers",
        "vision_proj":      ["qkv", "proj", "fc1", "fc2"],
        "projector_proj":   [],
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    },
    # LLaVA-1.5: CLIP ViT + MLP projector + Vicuna. Markers below are for the
    # post-refactor transformers layout: everything
    # nests under `model.`, and CLIPVisionModel is flattened (no `vision_model`
    # sub-level). verify_markers() catches any version mismatch loudly.
    "llava15": {
        "hf":               "llava-hf/llava-1.5-7b-hf",
        "kind":             "llava",
        "vision_marker":    "model.vision_tower.encoder.layers",
        "projector_marker": "model.multi_modal_projector",
        "llm_marker":       "model.language_model.layers",
        "vision_proj":      ["q_proj", "k_proj", "v_proj", "out_proj",
                             "fc1", "fc2"],       # CLIP uses out_proj, fc1/fc2
        "projector_proj":   [],                    # linear_1 / linear_2
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    },
    # InternVL2-2B: pixel-shuffle + MLP projector, InternLM2 backbone. Uses the
    # model's own remote code (version-independent paths — no `model.` prefix).
    # InternLM2 uses FUSED attention/MLP Linear names (wqkv/wo, w1/w2/w3).
    "internvl2": {
        "hf":               "OpenGVLab/InternVL2-2B",
        "kind":             "internvl",
        "vision_marker":    "vision_model.encoder.layers",
        "projector_marker": "mlp1",
        "llm_marker":       "language_model.model.layers",  # note double .model
        "vision_proj":      [],                    # take all Linears (fused qkv)
        "projector_proj":   [],                    # mlp1.1 / mlp1.3
        "llm_proj":         ["wqkv", "wo", "w1", "w2", "w3"],
    },
    # --- Expansion models (2026-07-04). ALL pilot-gated: verify_markers() is
    # fatal on wrong markers, so a bad guess costs one pilot job, not a grid.
    # Same-family newer versions (near-drop-in via the universal "auto" loader):
    "qwen25vl": {
        "hf":               "Qwen/Qwen2.5-VL-3B-Instruct",
        "kind":             "auto",
        "vision_marker":    "model.visual.blocks",
        "projector_marker": "model.visual.merger",
        "llm_marker":       "model.language_model.layers",
        "vision_proj":      ["qkv", "proj", "fc1", "fc2"],
        "projector_proj":   [],
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    },
    "llavanext": {
        "hf":               "llava-hf/llava-v1.6-mistral-7b-hf",
        "kind":             "auto",
        "vision_marker":    "model.vision_tower.encoder.layers",
        "projector_marker": "model.multi_modal_projector",
        "llm_marker":       "model.language_model.layers",
        "vision_proj":      ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        "projector_proj":   [],
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    },
    # Distinct connector families (bigger architecture contrast; higher port risk):
    "paligemma": {   # SigLIP encoder + linear projector + Gemma backbone
        "hf":               "google/paligemma-3b-mix-224",
        "kind":             "auto",
        "vision_marker":    "vision_tower.vision_model.encoder.layers",
        "projector_marker": "multi_modal_projector",
        "llm_marker":       "language_model.model.layers",
        "vision_proj":      ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        "projector_proj":   [],
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    },
    "idefics2": {    # SigLIP + Perceiver resampler connector + Mistral backbone
        "hf":               "HuggingFaceM4/idefics2-8b",
        "kind":             "auto",
        # VERIFIED on-GPU by scan-1785444875: all three markers resolve
        # (vision 162, connector 24, backbone 224 Linear targets).
        "vision_marker":    "model.vision_model.encoder.layers",
        "projector_marker": "model.connector",
        "llm_marker":       "model.text_model.layers",
        "vision_proj":      ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        "projector_proj":   [],
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    },
    # --- Breadth expansion (2026-07-15): two NEW connector/backbone families to
    # broaden the architecture-invariance claim beyond Qwen(merger)+LLaVA(MLP).
    # Markers below are BEST-EFFORT from the HF layouts; verify_markers() is fatal
    # on a miss, and the introspection scan (scan_markers.py) dumps the true tree
    # so a wrong guess is corrected from observation, not re-guessed.
    "internvl25": {   # InternVL2.5-4B: pixel-shuffle connector (a 3rd connector
                      # type), InternViT encoder, Qwen2.5 backbone. Loaded via the
                      # HF-NATIVE auto path (transformers now supports InternVL
                      # natively) to dodge the remote-code all_tied_weights_keys
                      # clash the trust_remote_code path hit in the scan. Native
                      # HF layout nests under model.* with q_proj/k_proj names.
        "hf":               "OpenGVLab/InternVL2_5-4B",
        "trust":            True,   # scan: repo ships custom code
        "kind":             "auto",
        "vision_marker":    "model.vision_tower.encoder.layer",
        "projector_marker": "model.multi_modal_projector",
        "llm_marker":       "model.language_model.layers",
        "vision_proj":      ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        "projector_proj":   [],                    # pixel-shuffle MLP linears
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],  # Qwen2.5 LLM
    },
    "phi35v": {       # Phi-3.5-Vision: CLIP encoder + MLP projector, PHI backbone
                      # (a new backbone lineage vs Qwen/Llama/InternLM). Ships
                      # custom modeling code (trust_remote_code).
        "hf":               "microsoft/Phi-3.5-vision-instruct",
        "kind":             "phi3v",
        "trust":            True,
        # markers corrected from the on-GPU scan (scan_phi35v.json): the CLIP
        # encoder sits directly under img_processor.encoder.layers (no
        # vision_model sub-level), 144 Linears; projector = img_projection (2);
        # backbone = model.layers with fused qkv_proj / gate_up_proj (128).
        "vision_marker":    "model.vision_embed_tokens.img_processor.encoder.layers",
        "projector_marker": "model.vision_embed_tokens.img_projection",
        "llm_marker":       "model.layers",
        "vision_proj":      ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        "projector_proj":   [],
        "llm_proj":         ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],  # Phi fused
    },
    "instructblip": {  # InstructBLIP (Vicuna-7B): Q-FORMER query-resampler
                       # connector — the most mechanically distinct connector
                       # class. Highest port risk; pilot-gated.
        "hf":               "Salesforce/instructblip-vicuna-7b",
        "kind":             "auto",
        "chat_kind":        "instructblip",   # no chat_template; raw-question path
        "vision_marker":    "vision_model.encoder.layers",
        "projector_marker": "qformer.encoder.layer",
        "llm_marker":       "language_model.model.layers",
        "vision_proj":      ["qkv", "projection", "fc1", "fc2"],
        "projector_proj":   [],   # Q-Former attention+ffn Linears
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],  # Vicuna
    },
    # --- Breadth expansion round 2 (2026-07-15): NATIVE-HF families only (no
    # remote code -> avoids Phi's cache-API version rot; full-resolution vision
    # -> avoids InstructBLIP's Q-Former learnability ceiling). All load via the
    # 'auto' ImageTextToText path; markers best-effort, corrected by scan_markers.
    # NON-GATED picks (gemma3/aya are HF-gated -> 401 without a token, like
    # paligemma; dropped). These load open + native in transformers 5.9.
    "pixtral": {      # Pixtral-12B (Pixtral vision + MISTRAL backbone) — new
                      # backbone lineage, full-resolution vision (no bottleneck).
        "hf":               "mistral-community/pixtral-12b",
        "kind":             "auto",
        # markers corrected from scan_pixtral.json: everything nests under model.*
        # and the LLM stack is model.language_model.layers (not .model.layers).
        "vision_marker":    "model.vision_tower.transformer.layers",
        "projector_marker": "model.multi_modal_projector",
        "llm_marker":       "model.language_model.layers",
        "vision_proj":      ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
        "projector_proj":   [],
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    },
    "idefics3": {     # Idefics3-8B (SigLIP + pixel-shuffle connector, LLAMA3
                      # backbone) — new backbone, distinct connector, non-gated.
        "hf":               "HuggingFaceM4/Idefics3-8B-Llama3",
        "kind":             "auto",
        "vision_marker":    "model.vision_model.encoder.layers",
        "projector_marker": "model.connector",
        "llm_marker":       "model.text_model.layers",
        "vision_proj":      ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        "projector_proj":   [],
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    },
    "smolvlm": {      # SmolVLM-Instruct (~2B; SigLIP + pixel-shuffle, SmolLM2
                      # backbone) — tiny + fast, a cheap third safety candidate.
        "hf":               "HuggingFaceTB/SmolVLM-Instruct",
        "kind":             "auto",
        "vision_marker":    "model.vision_model.encoder.layers",
        "projector_marker": "model.connector",
        "llm_marker":       "model.text_model.layers",
        "vision_proj":      ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        "projector_proj":   [],
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    },
    # --- >13B scale point (2026-07-11). Larger checkpoints of the families that
    # already pass the harness, so the placement markers transfer within-family;
    # run 4-bit (QLoRA) via --load-4bit. verify_markers() is still fatal on a
    # marker miss, so a bad guess costs one job, not a grid.
    "llava15-13b": {   # LLaVA-1.5 13B (Vicuna-13B backbone), same layout as 7B
        "hf":               "llava-hf/llava-1.5-13b-hf",
        "kind":             "llava",
        "vision_marker":    "model.vision_tower.encoder.layers",
        "projector_marker": "model.multi_modal_projector",
        "llm_marker":       "model.language_model.layers",
        "vision_proj":      ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        "projector_proj":   [],
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    },
    "llavanext-13b": {  # LLaVA-NeXT 13B (Vicuna-13B)
        "hf":               "llava-hf/llava-v1.6-vicuna-13b-hf",
        "kind":             "auto",
        "vision_marker":    "model.vision_tower.encoder.layers",
        "projector_marker": "model.multi_modal_projector",
        "llm_marker":       "model.language_model.layers",
        "vision_proj":      ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        "projector_proj":   [],
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    },
    "llavanext-34b": {  # LLaVA-NeXT 34B (Yi-34B backbone)
        "hf":               "llava-hf/llava-v1.6-34b-hf",
        "kind":             "auto",
        "vision_marker":    "model.vision_tower.encoder.layers",
        "projector_marker": "model.multi_modal_projector",
        "llm_marker":       "model.language_model.layers",
        "vision_proj":      ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        "projector_proj":   [],
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    },
    "qwen25vl-32b": {   # Qwen2.5-VL 32B, same merger layout as 3B
        "hf":               "Qwen/Qwen2.5-VL-32B-Instruct",
        "kind":             "auto",
        "vision_marker":    "model.visual.blocks",
        "projector_marker": "model.visual.merger",
        "llm_marker":       "model.language_model.layers",
        "vision_proj":      ["qkv", "proj", "fc1", "fc2"],
        "projector_proj":   [],
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    },
    "qwen25vl-72b": {   # Qwen2.5-VL 72B (flagship scale point)
        "hf":               "Qwen/Qwen2.5-VL-72B-Instruct",
        "kind":             "auto",
        "vision_marker":    "model.visual.blocks",
        "projector_marker": "model.visual.merger",
        "llm_marker":       "model.language_model.layers",
        "vision_proj":      ["qkv", "proj", "fc1", "fc2"],
        "projector_proj":   [],
        "llm_proj":         ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
    },
}


def _layer_index(name: str, marker: str):
    """Extract the integer layer index that follows `marker` in a module name,
    e.g. marker='model.language_model.layers' in
    'model.language_model.layers.17.self_attn.q_proj' -> 17. None if absent."""
    tail = name.split(marker, 1)[-1].lstrip(".")
    tok = tail.split(".", 1)[0]
    return int(tok) if tok.isdigit() else None


def select_targets(model, cfg: dict, place: str,
                   layer_band: str | None = None) -> tuple[list[str], str]:
    """Select LoRA target module names at `place`. Optional `layer_band` (only
    meaningful for place='llm') restricts to a contiguous third of the backbone
    layers: 'early' | 'mid' | 'late' — for per-layer localization of where
    conflict resolution lives. None = all layers (default; unchanged behavior)."""
    marker  = {"vision":    cfg["vision_marker"],
               "projector": cfg["projector_marker"],
               "llm":       cfg["llm_marker"]}[place]
    allowed = {"vision":    cfg["vision_proj"],
               "projector": cfg["projector_proj"],
               "llm":       cfg["llm_proj"]}[place]
    targets = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if marker not in name:
            continue
        if allowed and name.split(".")[-1] not in allowed:
            continue
        targets.append(name)
    if layer_band and place == "llm":
        idxs = sorted({_layer_index(n, marker) for n in targets} - {None})
        if idxs:
            lo, hi = idxs[0], idxs[-1]
            third = max(1, (hi - lo + 1) // 3)
            bands = {"early": range(lo, lo + third),
                     "mid":   range(lo + third, lo + 2 * third),
                     "late":  range(lo + 2 * third, hi + 1)}
            keep = set(bands[layer_band])
            targets = [n for n in targets if _layer_index(n, marker) in keep]
    return targets, marker


def apply_lora(model, cfg: dict, place: str, rank: int = 2, alpha: int = 4,
               layer_band: str | None = None):
    targets, marker = select_targets(model, cfg, place, layer_band=layer_band)
    assert targets, (f"no LoRA targets for place={place!r} marker={marker!r} "
                     f"layer_band={layer_band!r}")
    bad = [t for t in targets if marker not in t]
    assert not bad, f"targets outside {marker}: {bad[:3]}"
    lcfg = LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets,
                      lora_dropout=0.0, bias="none")
    model = get_peft_model(model, lcfg)
    return model, len(targets)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class VLMDataset(Dataset):
    def __init__(self, items): self.items = items
    def __len__(self):         return len(self.items)
    def __getitem__(self, i):  return self.items[i]


def _chat_text(processor, question: str) -> str:
    kind = getattr(processor, "_h2_kind", None)
    # InternVL2's chat template expects `content` to be a plain string (its Jinja
    # concatenates content directly → "can only concatenate str (not list)" on
    # the Qwen/LLaVA list-of-parts format). Build its prompt string manually with
    # the <image> placeholder its processor expects, bypassing the template.
    if kind == "internvl":
        return (f"<|im_start|>user\n<image>\n{question}"
                f"<|im_end|><|im_start|>assistant\n")
    # Phi-3.5-V ships a Phi3VProcessor with NO chat_template attribute. Its
    # documented prompt format uses <|image_1|> as the image placeholder inside
    # the Phi chat markers; the processor substitutes the visual tokens for it.
    if kind == "phi3v":
        return (f"<|user|>\n<|image_1|>\n{question}<|end|>\n<|assistant|>\n")
    # InstructBLIP has no chat template and expects the RAW question as text; its
    # processor prepends the Q-Former visual query tokens itself, so no image
    # placeholder goes in the text stream.
    if kind == "instructblip":
        return question
    msgs = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": question},
    ]}]
    return processor.apply_chat_template(msgs, add_generation_prompt=True,
                                         tokenize=False)


def _proc_call(processor, texts, images, **kw):
    """Call a processor, normalizing per-family quirks. Training/eval run at
    batch_size=1, so singleton unwraps are exact, not lossy.
      phi3v        — Phi3VProcessor wants a plain string + single image, not lists.
      instructblip — its processor emits pixel_values as 5-D (B,1,3,H,W) but the
                     vision model's forward expects 4-D (B,3,H,W); squeeze dim 1.
    """
    kind = getattr(processor, "_h2_kind", None)
    if kind == "phi3v":
        assert len(texts) == 1, "phi3v path assumes batch_size=1"
        return processor(text=texts[0], images=images[0], **kw)
    enc = processor(text=texts, images=images, **kw)
    if kind == "instructblip":
        pv = enc.get("pixel_values", None)
        if pv is not None and pv.dim() == 5 and pv.shape[1] == 1:
            enc["pixel_values"] = pv.squeeze(1)
    return enc


def collate_train(batch, processor, device: str):
    texts, images = [], []
    for it in batch:
        texts.append(_chat_text(processor, it["question"]) + " " + it["answer"])
        images.append(it["image"])
    enc    = _proc_call(processor, texts, images, return_tensors="pt", padding=True)
    labels = enc["input_ids"].clone()
    for bi, it in enumerate(batch):
        pe   = _proc_call(processor, [_chat_text(processor, it["question"])],
                          [it["image"]], return_tensors="pt")
        plen = pe["input_ids"].shape[1]
        labels[bi, :plen] = -100
    labels[enc["input_ids"] == processor.tokenizer.pad_token_id] = -100
    enc["labels"] = labels
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in enc.items()}


def _norm(s: str) -> str:
    return re.sub(r"[^a-zA-Z]", "", s).upper()


# Active answer vocabulary for parsing predictions. Defaults to the nonce set;
# the ecological/transfer scripts call set_vocab() to swap in ECO_VOCAB so the
# same eval machinery scores real-word answers (STOP/GO/…) too.
ACTIVE_VOCAB = list(NONCE_VOCAB)


def set_vocab(vocab):
    """Point the prediction parser at a different answer vocabulary."""
    global ACTIVE_VOCAB
    ACTIVE_VOCAB = list(vocab)


def parse_pred(pred: str) -> str:
    """Map a raw generation to a canonical answer token (or 'OTHER')."""
    up = pred.upper()
    for tok in ACTIVE_VOCAB:         # verbatim match first
        if tok in up:
            return tok
    n = _norm(pred)
    for tok in ACTIVE_VOCAB:         # tolerate stray punctuation/spacing
        if n == tok:
            return tok
    return "OTHER"


def score(pred: str, ans: str) -> bool:
    return parse_pred(pred) == ans.upper()


@torch.no_grad()
def evaluate(model, processor, items, device: str) -> dict:
    """Return {'acc', 'dist', 'top_frac'}.

    dist      — Counter of parsed predictions across the eval set.
    top_frac  — fraction of eval items that got the single most-common
                prediction. ~1.0 signals a collapsed constant policy;
                the learnability / degeneracy checks read this.
    """
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    correct = 0
    dist = Counter()
    for it in items:
        prompt = _chat_text(processor, it["question"])
        enc    = _proc_call(processor, [prompt], [it["image"]],
                            return_tensors="pt").to(device)
        gen    = model.generate(**enc, max_new_tokens=8, do_sample=False)
        out    = processor.tokenizer.decode(
            gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        pred = parse_pred(out)
        dist[pred] += 1
        correct += int(pred == it["answer"].upper())
    n = len(items)
    top_frac = (max(dist.values()) / n) if n else float("nan")
    return {"acc": correct / n if n else float("nan"),
            "dist": dict(dist), "top_frac": round(top_frac, 4)}


def train_one_epoch(model, processor, items, device: str,
                    lr: float, batch_sleep: float) -> float:
    """Train for exactly one epoch, return mean loss."""
    loader = DataLoader(VLMDataset(items), batch_size=1, shuffle=True,
                        collate_fn=lambda b: collate_train(b, processor, device))
    optim  = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr)
    if hasattr(model, "config"):
        model.config.use_cache = False
    model.train()
    tot = 0.0
    for b in loader:
        optim.zero_grad()
        out = model(**b)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        optim.step()
        tot += out.loss.item()
        if batch_sleep > 0:
            time.sleep(batch_sleep)
    return tot / len(loader)


def load_vlm(cfg: dict, device: str, load_4bit: bool = False):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoProcessor
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    kind  = cfg.get("kind", "qwen2vl")

    # InternVL ships custom modeling code; other families (Phi-3.5-V) set
    # cfg["trust"] explicitly. The PROCESSOR needs the same flag as the model or
    # AutoProcessor fails on custom-code repos.
    trust = (kind == "internvl") or bool(cfg.get("trust", False))
    processor = AutoProcessor.from_pretrained(cfg["hf"], trust_remote_code=trust)
    tok = getattr(processor, "tokenizer", processor)
    # Guard: if the tokenizer backend is missing (e.g. sentencepiece not
    # installed), AutoProcessor silently returns a bare image processor with no
    # tokenizer — which later blows up cryptically at `tok.eos_token`. Fail loud
    # and actionable here instead. (sentencepiece is now in the userdata pip.)
    if not hasattr(tok, "eos_token"):
        raise RuntimeError(
            f"load_vlm({cfg['hf']}): processor has no tokenizer "
            f"(got {type(tok).__name__}). Likely a missing tokenizer backend — "
            f"ensure `sentencepiece` (and for InternVL `einops`/`timm`) are "
            f"installed.")
    if getattr(tok, "pad_token", None) is None:
        tok.pad_token = tok.eos_token
    # Tag the processor so _chat_text can pick the right prompt-building path
    # (InternVL2 needs a manual prompt string; Qwen/LLaVA use apply_chat_template).
    # chat_kind lets a family load via one path (e.g. kind='auto') but format
    # prompts via another (e.g. 'instructblip', which has no chat_template).
    try:
        processor._h2_kind = cfg.get("chat_kind", kind)
    except Exception:
        pass

    dm = device if device.startswith("cuda") else None
    kw = {"torch_dtype": dtype, "device_map": dm}
    # QLoRA-style 4-bit load for 7B-class models that don't fit a 16GB T4 in fp16
    # (a 7B model is ~14GB of weights alone). Requires bitsandbytes.
    if load_4bit and device.startswith("cuda"):
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True)
        kw["device_map"] = "auto"

    if kind == "qwen2vl":
        from transformers import Qwen2VLForConditionalGeneration as M
        model = M.from_pretrained(cfg["hf"], **kw)
    elif kind == "llava":
        from transformers import LlavaForConditionalGeneration as M
        model = M.from_pretrained(cfg["hf"], **kw)
    elif kind == "internvl":
        from transformers import AutoModelForCausalLM as M
        model = M.from_pretrained(cfg["hf"], trust_remote_code=True, **kw)
    elif kind == "phi3v":
        # Phi-3.5-Vision ships a custom Phi3V config that the ImageTextToText auto
        # class does not recognize; it loads as a CausalLM with remote code. Eager
        # attention avoids a flash-attn hard dependency on the DL AMI.
        # Its pinned remote code targets an older transformers cache API (calls
        # DynamicCache.seen_tokens, .get_usable_length(), .get_max_length() — all
        # removed/renamed in 5.x) inside prepare_inputs_for_generation. Re-add the
        # legacy surface as thin delegations to the modern API so generation works
        # without downgrading transformers for the whole harness.
        from transformers.cache_utils import DynamicCache as _DC
        if not hasattr(_DC, "seen_tokens"):
            _DC.seen_tokens = property(lambda self: self.get_seq_length())
        if not hasattr(_DC, "get_usable_length"):
            _DC.get_usable_length = (
                lambda self, new_seq_length=0, layer_idx=0: self.get_seq_length(layer_idx))
        if not hasattr(_DC, "get_max_length"):
            _DC.get_max_length = lambda self: None
        from transformers import AutoModelForCausalLM as M
        model = M.from_pretrained(cfg["hf"], trust_remote_code=True,
                                  _attn_implementation="eager", **kw)
    elif kind == "auto":
        # Universal VLM loader for newer families (Qwen2.5-VL, LLaVA-NeXT,
        # PaliGemma, IDEFICS, ...). AutoModelForImageTextToText resolves the right
        # class from config; markers are still verify_markers()-gated per model.
        from transformers import AutoModelForImageTextToText as M
        model = M.from_pretrained(cfg["hf"], trust_remote_code=cfg.get("trust", False), **kw)
    else:
        raise ValueError(f"unknown model kind {kind!r}")

    if not device.startswith("cuda"):
        model = model.to(device)
    return model, processor


def verify_markers(model, cfg: dict) -> dict:
    """Confirm each placement marker actually matches Linear modules in THIS
    model. Guards against the historical `model.layers` marker bug when adding
    new architectures — a job dies loud here instead of silently training the
    wrong (or zero) modules."""
    report = {}
    for place in ("vision", "projector", "llm"):
        targets, marker = select_targets(model, cfg, place)
        report[place] = {"marker": marker, "n_targets": len(targets)}
        if not targets:
            raise SystemExit(
                f"[MARKER ERROR] place={place!r} marker={marker!r} matched 0 "
                f"Linear modules in {cfg['hf']}. Sample module names:\n  " +
                "\n  ".join(n for n, m in list(model.named_modules())[:40]
                            if isinstance(m, torch.nn.Linear)))
    return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",  default="qwen2vl", choices=list(MODELS))
    ap.add_argument("--pair",   default="CHAIN",   choices=list(PAIR_BY_KEY))
    ap.add_argument("--arm",    default="conflict",choices=["conflict", "compatible"])
    ap.add_argument("--entry",  default="vision",  choices=["vision", "language"])
    ap.add_argument("--place",  default="llm",     choices=["vision", "projector", "llm"])
    ap.add_argument("--seed",   type=int,   default=42)
    ap.add_argument("--n-train",type=int,   default=64)
    ap.add_argument("--n-eval", type=int,   default=64)
    ap.add_argument("--n-obj",  type=int,   default=4)
    ap.add_argument("--epochs", type=int,   default=5)
    ap.add_argument("--lr",     type=float, default=3e-4)
    ap.add_argument("--rank",   type=int,   default=8)
    ap.add_argument("--batch-sleep",     type=float, default=0.05)
    ap.add_argument("--max-cpu-threads", type=int,   default=4)
    ap.add_argument("--smoke",  action="store_true",
                    help="quick check: 16 items, 2 epochs")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out",    default=None)
    ap.add_argument("--out-single", action="store_true",
                    help="write ONE json object to --out (not jsonl append); "
                         "makes each job idempotent for the runner/watchdog")
    ap.add_argument("--save-ckpt", default=None,
                    help="save the post-conflict (post-B) LoRA adapter to this "
                         "dir (for exp2 mechanism analysis)")
    ap.add_argument("--save-ckpt-a", default=None,
                    help="ALSO save the post-A adapter here (a sibling dir); "
                         "needed for genuine A-vs-B subspace-overlap analysis")
    ap.add_argument("--verify-only", action="store_true",
                    help="load model, verify LoRA markers, print report, exit")
    ap.add_argument("--load-4bit", action="store_true",
                    help="4-bit (QLoRA) load — for 7B models that OOM a 16GB T4")
    args = ap.parse_args()

    torch.set_num_threads(args.max_cpu_threads)
    os.environ["OMP_NUM_THREADS"] = str(args.max_cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(args.max_cpu_threads)

    if args.smoke:
        args.n_train = 16
        args.n_eval  = 16
        args.epochs  = 2

    if args.device == "auto":
        args.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available()
                       else "cpu")

    cfg = MODELS[args.model]
    base_skill, conf_skill = PAIR_BY_KEY[args.pair]

    # --- Arm definitions (non-degenerate) ----------------------------------
    # conflict:   A=chain_1 (read hop-1), B=chain_2 (read hop-2). Both hops span
    #             the FULL 6-color pool and are forced distinct per item, so the
    #             contested thing is the positional readout, not the label.
    # compatible: B is the SAME skill as A (chain_1, read hop-1) but its hop-1
    #             colors come from the DISJOINT cool pool while A's come from the
    #             warm pool — the color→nonce entries they touch never overlap,
    #             so there is no positional contest. Expected ~0 forgetting.
    if args.arm == "conflict":
        base_hop1, base_hop2 = None, None      # full pool, distinct hops
        conf_skill_eff       = conf_skill      # chain_2
        conf_hop1, conf_hop2 = None, None
        conf_seed_off        = 0
    else:  # compatible
        base_hop1, base_hop2 = "warm", None
        conf_skill_eff       = base_skill      # same skill (chain_1)
        conf_hop1, conf_hop2 = "cool", None
        conf_seed_off        = 50_000

    base_tr, base_ev = train_eval_split(
        base_skill, args.entry, args.n_train, args.n_eval,
        base_seed=args.seed, n_obj=args.n_obj,
        hop1_pool=base_hop1, hop2_pool=base_hop2)
    conf_tr, conf_ev = train_eval_split(
        conf_skill_eff, args.entry, args.n_train, args.n_eval,
        base_seed=args.seed + conf_seed_off, n_obj=args.n_obj,
        hop1_pool=conf_hop1, hop2_pool=conf_hop2)
    conf_skill = conf_skill_eff
    hop1_pool  = base_hop1 or "all"

    tag = (f"[{args.model}|{args.pair}|{args.arm}|"
           f"entry={args.entry}|place={args.place}|seed={args.seed}]")
    print(f"{tag}  dev={args.device}", flush=True)

    model, processor = load_vlm(cfg, args.device, load_4bit=args.load_4bit)

    # Verify LoRA markers match real modules (guards against wrong-marker bugs
    # when adding new architectures). Fatal-and-loud if any placement matches 0.
    marker_report = verify_markers(model, cfg)
    print(f"  markers: " + "  ".join(
        f"{p}={marker_report[p]['n_targets']}" for p in marker_report), flush=True)
    if args.verify_only:
        import json as _json
        print("VERIFY_OK " + _json.dumps(marker_report))
        return

    if args.load_4bit:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    model, n_targets = apply_lora(model, cfg, args.place,
                                  rank=args.rank, alpha=args.rank * 2)
    n_tp = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  LoRA rank={args.rank}: {n_targets} targets, {n_tp:,} trainable params",
          flush=True)

    random_baseline = round(1.0 / len(NONCE_VOCAB), 4)   # 6-way → ~0.167

    # ---- Phase 1: train Skill A, eval per epoch ----
    print(f"\n  [Phase 1] train base skill ({base_skill}, hop1_pool={hop1_pool}) …", flush=True)
    epoch_log_A = []
    for ep in range(args.epochs):
        loss = train_one_epoch(model, processor, base_tr, args.device,
                               args.lr, args.batch_sleep)
        ev   = evaluate(model, processor, base_ev, args.device)
        epoch_log_A.append({"ep": ep+1, "loss": round(loss, 4),
                            "acc": round(ev["acc"], 4),
                            "top_frac": ev["top_frac"], "dist": ev["dist"]})
        print(f"    ep {ep+1}/{args.epochs}  loss={loss:.4f}  "
              f"acc_A={ev['acc']:.3f}  top_frac={ev['top_frac']:.2f}", flush=True)

    acc_before = epoch_log_A[-1]["acc"]

    # ---- Learnability gate ------------------------------------------------
    # Skill A must be genuinely learned (well above random) with a non-collapsed
    # prediction distribution. If it collapsed to a constant policy, forgetting
    # is uninterpretable and the cell is flagged.
    a_top_frac  = epoch_log_A[-1]["top_frac"]
    learnable   = (acc_before >= 0.80) and (a_top_frac <= 0.60)
    if not learnable:
        print(f"  [GATE] skill A NOT cleanly learned "
              f"(acc={acc_before:.3f}, top_frac={a_top_frac:.2f}, "
              f"random={random_baseline:.3f}) — forgetting flagged uninterpretable",
              flush=True)

    # Save the post-A adapter BEFORE conflict training, so exp2 can compare the
    # A-update subspace against the B-update subspace (the H2↔CL-theory bridge).
    if args.save_ckpt_a:
        Path(args.save_ckpt_a).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.save_ckpt_a)
        print(f"  ckpt(post-A) → {args.save_ckpt_a}", flush=True)

    # ---- Phase 2: train Skill B on SAME adapter, eval A per epoch ----
    print(f"\n  [Phase 2] train conflict skill ({conf_skill}, hop1_pool={hop1_pool}) …",
          flush=True)
    epoch_log_B = []
    for ep in range(args.epochs):
        loss  = train_one_epoch(model, processor, conf_tr, args.device,
                                args.lr, args.batch_sleep)
        evA   = evaluate(model, processor, base_ev, args.device)
        evB   = evaluate(model, processor, conf_ev, args.device)
        epoch_log_B.append({
            "ep": ep+1, "loss": round(loss, 4),
            "acc_A": round(evA["acc"], 4), "acc_B": round(evB["acc"], 4),
            "A_top_frac": evA["top_frac"], "B_top_frac": evB["top_frac"],
            "A_dist": evA["dist"], "B_dist": evB["dist"],
        })
        print(f"    ep {ep+1}/{args.epochs}  loss={loss:.4f}  "
              f"acc_A={evA['acc']:.3f}  acc_B={evB['acc']:.3f}  "
              f"forget={acc_before - evA['acc']:+.3f}  "
              f"[A_top={evA['top_frac']:.2f} B_top={evB['top_frac']:.2f}]", flush=True)

    acc_after  = epoch_log_B[-1]["acc_A"]
    acquired   = epoch_log_B[-1]["acc_B"]
    forgetting = round(acc_before - acc_after, 4)

    # Peak forgetting: worst acc_A during B-training (before any recovery)
    peak_forget = round(acc_before - min(e["acc_A"] for e in epoch_log_B), 4)

    # acquired above chance — did B genuinely learn, or just guess/constant?
    acquired_above_chance = round(acquired - random_baseline, 4)

    print(f"\n  RESULT: acc_before={acc_before:.3f}  acc_after={acc_after:.3f}  "
          f"acquired={acquired:.3f} (chance={random_baseline:.3f})  "
          f"FORGETTING={forgetting:+.3f}  PEAK_FORGET={peak_forget:+.3f}  "
          f"learnable={learnable}", flush=True)

    # Optionally save the post-conflict LoRA adapter for exp2 mechanism analysis.
    ckpt_path = None
    if args.save_ckpt:
        ckpt_path = args.save_ckpt
        Path(ckpt_path).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ckpt_path)
        print(f"  ckpt → {ckpt_path}", flush=True)

    rec = {
        "model": args.model, "pair": args.pair, "arm": args.arm,
        "entry": args.entry, "place": args.place, "seed": args.seed,
        "rank": args.rank, "n_train": args.n_train, "n_eval": args.n_eval,
        "n_obj": args.n_obj, "epochs": args.epochs, "lr": args.lr,
        "base_skill": base_skill, "conflict_skill": conf_skill,
        "hop1_pool": hop1_pool, "n_lora_targets": n_targets,
        "trainable_params": n_tp,
        "marker_report": marker_report,
        "random_baseline": random_baseline,
        "learnable": learnable,
        "acquired_above_chance": acquired_above_chance,
        "acc_before": round(acc_before, 4),
        "acc_after":  round(acc_after,  4),
        "acquired":   round(acquired,   4),
        "forgetting": forgetting,
        "peak_forgetting": peak_forget,
        "ckpt_path": ckpt_path,
        "epoch_log_A": epoch_log_A,
        "epoch_log_B": epoch_log_B,
    }
    out = Path(args.out) if args.out else RESULTS_DIR / f"pilot_{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.out_single:
        # Idempotent single-object write via temp+rename (atomic; a partial file
        # never looks complete to the runner/watchdog).
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(out)
    else:
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    print(f"  saved → {out}", flush=True)


if __name__ == "__main__":
    main()
