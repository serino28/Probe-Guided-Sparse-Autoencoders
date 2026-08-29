"""
Extract LLaMA-3.1-8B residual activations for sentiment splits.

Reads pre-prepared NPZ splits from data_raw/sentiment/ and OOD files from
data_raw/sentiment/ood/, then extracts last-position residual activations at
the selected layers in a single forward pass per batch.

Main splits:
  data_raw/sentiment/split_probe_8k.npz    → sentiment_probe_8k_L{layer}.pt
  data_raw/sentiment/split_tuning_100k.npz → sentiment_tuning_100k_L{layer}.pt
  data_raw/sentiment/split_test.npz        → sentiment_test_L{layer}.pt

OOD splits (data_raw/sentiment/ood/amazon_{lang}_10k.npz):
  → data_raw/sentiment_llama/amazon_{lang}_L{layer}.pt

Output format (all files):
  {"activations": float16 [N, d_in], "labels": float32 [N]}

Layers default: read from results/sentiment/layer_selection_llama.json
(run data.llama_sentiment_layer_sweep first if that file doesn't exist).

Usage:
  CUDA_VISIBLE_DEVICES=1 python -m data.extract_llama_sentiment --layers 24 25 26 27
  CUDA_VISIBLE_DEVICES=1 python -m data.extract_llama_sentiment --splits tuning_100k test
  CUDA_VISIBLE_DEVICES=1 python -m data.extract_llama_sentiment --no_ood --force
"""
import argparse
import gc
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

MODEL_NAME  = "meta-llama/Llama-3.1-8B"
BATCH_SIZE  = 32      # smaller than Gemma due to 8B model
MAX_LENGTH  = 128
IN_DIR      = "./data_raw/sentiment"
OOD_DIR     = "./data_raw/sentiment/ood"
OUT_DIR     = "./data_raw/sentiment_llama"
LOG_DIR     = "./logs/sentiment"
LAYER_SEL   = "./results/sentiment/layer_selection_llama.json"

MAIN_SPLITS = {
    "probe_8k":    "split_probe_8k.npz",
    "tuning_100k": "split_tuning_100k.npz",
    "test":        "split_test.npz",
}
OOD_KEYS = ["amazon_en", "amazon_de", "amazon_es", "amazon_fr", "amazon_ja"]


def ts():
    return datetime.now().strftime("%H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def resolve_layers(cli_layers):
    """Use CLI layers if given, else read from layer_selection_llama.json."""
    if cli_layers:
        return cli_layers
    if os.path.exists(LAYER_SEL):
        with open(LAYER_SEL) as f:
            sel = json.load(f)
        layers = sel.get("selected_layers", [])
        log(f"Layers from {LAYER_SEL}: {layers}")
        return layers
    raise RuntimeError(
        f"No --layers given and {LAYER_SEL} not found. "
        "Run data.llama_sentiment_layer_sweep first."
    )


# ---------------------------------------------------------------------------
# Activation extraction
# ---------------------------------------------------------------------------

def extract_activations(model, tokenizer, texts, layers, batch_size=BATCH_SIZE,
                        desc="batch"):
    """
    Multi-hook single forward pass.
    Uses hidden[:, -1, :] — last sequence position.
    Returns {layer: Tensor[N, d_in], float16}
    """
    acts = {l: [] for l in layers}

    def make_hook(layer_idx):
        def hook_fn(module, inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            acts[layer_idx].append(hidden[:, -1, :].detach().cpu().to(torch.float16))
        return hook_fn

    hooks = [model.model.layers[l].register_forward_hook(make_hook(l)) for l in layers]

    model.eval()
    try:
        with torch.no_grad():
            for i in tqdm(range(0, len(texts), batch_size), desc=f"  {desc}", ncols=80):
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
# Data loading helpers
# ---------------------------------------------------------------------------

def load_npz_split(path: str):
    d = np.load(path, allow_pickle=True)
    texts  = [str(t) for t in d["texts"]]
    labels = torch.tensor(d["labels"].astype(np.float32))
    return texts, labels


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="+", default=None,
                        help="Layers to extract (default: from layer_selection_llama.json)")
    parser.add_argument("--splits", type=str, nargs="+", default=None,
                        help="Subset of main splits to process (default: all)")
    parser.add_argument("--no_ood",  action="store_true",
                        help="Skip OOD extraction")
    parser.add_argument("--gpu_id",  type=int, default=0)
    parser.add_argument("--force",   action="store_true",
                        help="Re-extract even if output already exists")
    args = parser.parse_args()

    layers = resolve_layers(args.layers)
    device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    log("=" * 60)
    log("LLaMA-3.1-8B Sentiment Activation Extraction")
    log(f"Layers  : {layers}")
    log(f"Out dir : {OUT_DIR}")
    log(f"Device  : {device}")
    log("=" * 60)

    # ---- Determine what needs extracting ----
    splits_to_run = args.splits or list(MAIN_SPLITS.keys())

    def need_extract(prefix, lys):
        if args.force:
            return True
        return any(
            not os.path.exists(os.path.join(OUT_DIR, f"{prefix}_L{l}.pt"))
            for l in lys
        )

    main_needed = [s for s in splits_to_run if need_extract(f"sentiment_{s}", layers)]
    ood_needed  = [] if args.no_ood else [
        k for k in OOD_KEYS if need_extract(k, layers)
    ]

    if not main_needed and not ood_needed:
        log("All output files exist. Use --force to re-extract.")
        return

    log(f"Main splits to extract : {main_needed}")
    log(f"OOD keys to extract    : {ood_needed}")

    # ---- Load model ----
    log(f"Loading {MODEL_NAME} (bfloat16)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.bfloat16, device_map=device
    )
    model.eval()
    log("✓ Model loaded")

    # ---- Main splits ----
    for split_key in main_needed:
        npz_path = os.path.join(IN_DIR, MAIN_SPLITS[split_key])
        if not os.path.exists(npz_path):
            log(f"  ⚠ missing {npz_path}, skip")
            continue

        log(f"\n── {split_key} ──")
        texts, labels = load_npz_split(npz_path)
        log(f"  N={len(texts)}, pos={int(labels.sum())}, neg={int((1-labels).sum())}")

        acts = extract_activations(model, tokenizer, texts, layers, desc=split_key)

        for layer in layers:
            out_path = os.path.join(OUT_DIR, f"sentiment_{split_key}_L{layer}.pt")
            torch.save({"activations": acts[layer], "labels": labels}, out_path)
            log(f"  → {out_path}  shape={acts[layer].shape}")

        del acts
        gc.collect()

    # ---- OOD splits ----
    for ood_key in ood_needed:
        npz_path = os.path.join(OOD_DIR, f"{ood_key}_10k.npz")
        if not os.path.exists(npz_path):
            log(f"  ⚠ missing {npz_path}, skip")
            continue

        log(f"\n── OOD {ood_key} ──")
        texts, labels = load_npz_split(npz_path)
        log(f"  N={len(texts)}, pos={int(labels.sum())}, neg={int((1-labels).sum())}")

        acts = extract_activations(model, tokenizer, texts, layers, desc=ood_key)

        for layer in layers:
            out_path = os.path.join(OUT_DIR, f"{ood_key}_L{layer}.pt")
            torch.save({"activations": acts[layer], "labels": labels}, out_path)
            log(f"  → {out_path}  shape={acts[layer].shape}")

        del acts
        gc.collect()

    del model
    torch.cuda.empty_cache()
    gc.collect()

    log("\n" + "=" * 60)
    log("LLaMA sentiment activation extraction COMPLETE")
    log("=" * 60)


if __name__ == "__main__":
    main()
