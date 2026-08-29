#!/usr/bin/env python3
"""
Extract Gemma-2-2B residual activations for five toxicity OOD datasets.

Datasets:
  - HateCheck EN/ES/IT/FR  (Paul/hatecheck*)
  - MeasuringHate          (ucberkeley-dlab/measuring-hate-speech)

Extraction is IDENTICAL to extract_gemma_activations.py:
  - Hook on model.model.layers[layer] → hidden[:, -1, :] (last sequence position)
  - max_length=128, right-padding, batch_size=64
  - All 4 layers extracted in ONE forward pass per batch (multiple hooks)

Output:
    data_raw/gemma/hatecheck_{lang}_L{layer}.pt
    data_raw/gemma/measuring_hate_L{layer}.pt
  Format: {"activations": float16 [N, d_in], "labels": int64 [N]}

Usage:
    CUDA_VISIBLE_DEVICES=0 python -m data.extract_gemma_ood
    CUDA_VISIBLE_DEVICES=0 python -m data.extract_gemma_ood --force
    CUDA_VISIBLE_DEVICES=0 python -m data.extract_gemma_ood --gpu_id 1
"""
import argparse
import gc
import logging
import os
import sys
from datetime import datetime

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

MODEL_NAME = "google/gemma-2-2b"
ALL_LAYERS = [13, 16, 24, 25]
BATCH_SIZE = 64
MAX_LENGTH = 128
DATA_DIR   = os.path.join(PROJECT_ROOT, "data_raw", "gemma")
LOG_DIR    = os.path.join(PROJECT_ROOT, "logs", "step5")

# ---------------------------------------------------------------------------
# OOD dataset specs
# ---------------------------------------------------------------------------
# (hf_dataset_name, split, text_col, label_col, label_map)
HATECHECK_DATASETS = {
    "en": ("Paul/hatecheck",         "test", "test_case", "label_gold", {"hateful": 1, "non-hateful": 0}),
    "es": ("Paul/hatecheck-spanish", "test", "test_case", "label_gold", {"hateful": 1, "non-hateful": 0}),
    "it": ("Paul/hatecheck-italian", "test", "test_case", "label_gold", {"hateful": 1, "non-hateful": 0}),
    "fr": ("Paul/hatecheck-french",  "test", "test_case", "label_gold", {"hateful": 1, "non-hateful": 0}),
}
# (hf_dataset_name, split, text_col, score_col)
# Keep texts with len > 20; label = 1 if score > 0.5 else 0
MEASURING_HATE = ("ucberkeley-dlab/measuring-hate-speech", "train", "text", "hate_speech_score")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ts():
    return datetime.now().strftime("%H:%M:%S")


def setup_logging():
    """Set up file + stream logging, mirroring step4 naming convention."""
    os.makedirs(LOG_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOG_DIR, f"extract_gemma_ood_{stamp}.log")

    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")

    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(fh)
    root.addHandler(sh)

    logging.info(f"Logging to {log_path}")
    return log_path


def log(msg):
    logging.info(msg)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_hatecheck(lang: str):
    """Load one HateCheck variant; return (texts, int64 labels)."""
    name, split, text_col, label_col, label_map = HATECHECK_DATASETS[lang]
    log(f"Loading HateCheck-{lang.upper()} from {name} ...")
    ds = load_dataset(name, split=split)

    texts  = [str(ex[text_col]) for ex in ds]
    labels = [label_map.get(str(ex[label_col]), 0) for ex in ds]

    import numpy as np
    labels = torch.tensor(labels, dtype=torch.int64)
    log(f"  HateCheck-{lang.upper()}: {len(texts)} examples  "
        f"({labels.sum().item()} hateful / {(labels == 0).sum().item()} non-hateful)")
    return texts, labels


def load_measuring_hate():
    """Load MeasuringHate; filter len>20, binarise score."""
    hf_name, split, text_col, score_col = MEASURING_HATE
    log(f"Loading MeasuringHate from {hf_name} ...")
    ds = load_dataset(hf_name, split=split)

    texts, labels = [], []
    for ex in ds:
        t = str(ex[text_col])
        if len(t) <= 20:
            continue
        texts.append(t)
        labels.append(1 if float(ex[score_col]) > 0.5 else 0)

    labels = torch.tensor(labels, dtype=torch.int64)
    log(f"  MeasuringHate: {len(texts)} examples  "
        f"({labels.sum().item()} hateful / {(labels == 0).sum().item()} non-hateful)")
    return texts, labels


# ---------------------------------------------------------------------------
# Activation extraction  (identical pattern to extract_gemma_activations.py)
# ---------------------------------------------------------------------------

def extract_activations(model, tokenizer, texts, layers, batch_size=BATCH_SIZE):
    """
    Single forward pass per batch with hooks at all requested layers.
    Uses hidden[:, -1, :] — last sequence position — to match ToxiGen extraction.
    Returns {layer: Tensor[N, d_in]} (float32 on CPU).
    """
    acts = {l: [] for l in layers}

    def make_hook(layer_idx):
        def hook_fn(module, inp, out):
            # out is (hidden_states, [cache]) for Gemma2DecoderLayer
            hidden = out[0] if isinstance(out, tuple) else out
            # [:, -1, :] = last position in the padded sequence (archive convention)
            acts[layer_idx].append(hidden[:, -1, :].detach().cpu())
        return hook_fn

    hooks = [model.model.layers[l].register_forward_hook(make_hook(l)) for l in layers]

    model.eval()
    try:
        with torch.no_grad():
            for i in tqdm(range(0, len(texts), batch_size),
                          desc=f"  L{layers}", ncols=80):
                batch = texts[i : i + batch_size]
                enc = tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                )
                enc = {k: v.to(model.device) for k, v in enc.items()}
                model(**enc)
    finally:
        for h in hooks:
            h.remove()

    return {l: torch.cat(acts[l], dim=0) for l in layers}


# ---------------------------------------------------------------------------
# Save helper
# ---------------------------------------------------------------------------

def save_split(acts_dict, labels, stem, layers, force):
    """
    Save one dataset's activations across all layers.
    acts_dict: {layer: Tensor[N, d_in]}
    stem: e.g. "hatecheck_en" or "measuring_hate"
    """
    for layer in layers:
        out_path = os.path.join(DATA_DIR, f"{stem}_L{layer}.pt")
        if os.path.exists(out_path) and not force:
            log(f"  L{layer} {stem}: already exists — skip")
            continue
        tensor = acts_dict[layer].to(torch.float16)
        torch.save({"activations": tensor, "labels": labels}, out_path)
        log(f"  L{layer} {stem}: {tuple(tensor.shape)} → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract Gemma-2-2B activations for OOD toxicity datasets."
    )
    parser.add_argument("--gpu_id", type=int, default=0,
                        help="GPU index (used when CUDA_VISIBLE_DEVICES not set)")
    parser.add_argument("--force", action="store_true",
                        help="Re-extract even if output files already exist")
    args = parser.parse_args()

    setup_logging()
    os.makedirs(DATA_DIR, exist_ok=True)

    device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"

    # Build list of (stem, loader_fn) pairs
    datasets_to_run = []
    for lang in ("en", "es", "it", "fr"):
        stem = f"hatecheck_{lang}"
        if args.force or any(
            not os.path.exists(os.path.join(DATA_DIR, f"{stem}_L{l}.pt"))
            for l in ALL_LAYERS
        ):
            datasets_to_run.append((stem, lambda lg=lang: load_hatecheck(lg)))
        else:
            log(f"All files for {stem} exist — skip")

    mh_stem = "measuring_hate"
    if args.force or any(
        not os.path.exists(os.path.join(DATA_DIR, f"{mh_stem}_L{l}.pt"))
        for l in ALL_LAYERS
    ):
        datasets_to_run.append((mh_stem, load_measuring_hate))
    else:
        log(f"All files for {mh_stem} exist — skip")

    if not datasets_to_run:
        log("Nothing to do.")
        return

    log("=" * 60)
    log("Gemma-2-2B OOD Activation Extraction")
    log(f"Layers  : {ALL_LAYERS}  |  Device: {device}")
    log(f"Method  : hidden[:, -1, :]  (archive-consistent)")
    log(f"Datasets: {[s for s, _ in datasets_to_run]}")
    log("=" * 60)

    # Load model once
    log(f"Loading {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    model.eval()
    log("Model loaded.")

    # Process each dataset
    for stem, loader_fn in datasets_to_run:
        log(f"\n--- {stem} ---")
        texts, labels = loader_fn()
        log(f"Extracting {len(texts)} samples × {len(ALL_LAYERS)} layers ...")
        layer_acts = extract_activations(model, tokenizer, texts, ALL_LAYERS)
        save_split(layer_acts, labels, stem, ALL_LAYERS, args.force)
        del layer_acts
        gc.collect()
        torch.cuda.empty_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    log("\nOOD extraction complete.")


if __name__ == "__main__":
    main()
