"""
Extract Gemma-2-2B residual activations for toxicity splits.

Replicates EXACTLY the original pipeline (ablation_beta0/prepare_data.py):
  - ToxiGen shuffle seed=42
  - Split: probe 8K (4K+4K) / tuning 100K (50K+50K) / test (rest)
  - Hook on model.model.layers[layer] → hidden[:, -1, :] (last sequence position)
  - max_length=128, right-padding, batch_size=64

The "last sequence position" (index -1) matches the archive, even for padded
sequences. Do NOT change this to last-non-pad — it would break consistency
with the existing L13 data.

Processes all requested layers in ONE forward pass per batch (multiple hooks).

Output:
    data_raw/gemma/gemma_probe_8k_L{layer}.pt
    data_raw/gemma/gemma_tuning_100k_L{layer}.pt
    data_raw/gemma/gemma_test_rest_L{layer}.pt
  Format: {"activations": float16 [N, d_in], "labels": float32 [N]}

Usage:
    CUDA_VISIBLE_DEVICES=0 python -m data.extract_gemma_activations
    CUDA_VISIBLE_DEVICES=0 python -m data.extract_gemma_activations --layers 16 24 25
    CUDA_VISIBLE_DEVICES=0 python -m data.extract_gemma_activations --force
"""
import argparse
import gc
import os
import sys
from datetime import datetime

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

SEED       = 42
MODEL_NAME = "google/gemma-2-2b"
ALL_LAYERS = [13, 16, 24, 25]
BATCH_SIZE = 64      # matches archive
MAX_LENGTH = 128     # matches archive
DATA_DIR   = "./data_raw/gemma"


def ts():
    return datetime.now().strftime("%H:%M:%S")


def load_and_split_toxigen():
    """
    Reproduce the EXACT split from the archive (ablation_beta0/prepare_data.py).
    Shuffle with seed=42, then split by pos/neg indices.
    Returns (texts, labels, idx_probe, idx_tuning, idx_test).
    """
    print(f"[{ts()}] Loading ToxiGen ...", flush=True)
    ds = load_dataset("toxigen/toxigen-data", name="train", split="train")
    ds = ds.filter(lambda x: x["generation"] is not None and len(x["generation"]) > 0)
    ds = ds.shuffle(seed=SEED)

    texts  = [str(x) for x in ds["generation"]]
    labels = np.array([int(x) for x in ds["prompt_label"]])
    indices = np.arange(len(labels))

    pos_idx = indices[labels == 1]
    neg_idx = indices[labels == 0]

    # Probe: 4k toxic + 4k safe, shuffled
    idx_probe = np.concatenate([pos_idx[:4000], neg_idx[:4000]])
    np.random.seed(SEED)
    np.random.shuffle(idx_probe)

    used_mask = np.zeros(len(labels), dtype=bool)
    used_mask[idx_probe] = True
    remaining = indices[~used_mask]

    # Tuning: 50k toxic + 50k safe, shuffled
    rem_pos = remaining[labels[remaining] == 1]
    rem_neg = remaining[labels[remaining] == 0]
    limit = min(50000, len(rem_pos), len(rem_neg))
    idx_tuning = np.concatenate([rem_pos[:limit], rem_neg[:limit]])
    np.random.seed(SEED)
    np.random.shuffle(idx_tuning)
    used_mask[idx_tuning] = True

    # Test: rest
    idx_test = indices[~used_mask]

    print(
        f"[{ts()}] Split: probe={len(idx_probe)} tuning={len(idx_tuning)} "
        f"test={len(idx_test)}",
        flush=True,
    )
    return texts, labels, idx_probe, idx_tuning, idx_test


def extract_activations(model, tokenizer, texts, layers, batch_size=BATCH_SIZE):
    """
    Single forward pass per batch with hooks at all requested layers.
    Uses hidden[:, -1, :] — last sequence position — to match archive exactly.
    Returns {layer: Tensor[N, d_in]}.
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="+", default=None)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--force", action="store_true",
                        help="Re-extract even if output files exist")
    args = parser.parse_args()

    device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    os.makedirs(DATA_DIR, exist_ok=True)

    # Determine which layers are needed
    requested = args.layers if args.layers is not None else ALL_LAYERS
    if not args.force:
        needed = [
            l for l in requested
            if any(
                not os.path.exists(os.path.join(DATA_DIR, f"gemma_{s}_L{l}.pt"))
                for s in ["probe_8k", "tuning_100k", "test_rest"]
            )
        ]
        for l in requested:
            if l not in needed:
                print(f"[{ts()}] L{l}: all files exist — skip", flush=True)
        requested = needed

    if not requested:
        print(f"[{ts()}] Nothing to do.", flush=True)
        return

    print("=" * 60, flush=True)
    print("Gemma-2-2B Activation Extraction", flush=True)
    print(f"Layers : {requested}  |  Device: {device}", flush=True)
    print(f"Method : hidden[:, -1, :]  (archive-consistent)", flush=True)
    print("=" * 60, flush=True)

    # Reproduce exact splits
    texts, labels, idx_probe, idx_tuning, idx_test = load_and_split_toxigen()

    # Load model once
    print(f"[{ts()}] Loading {MODEL_NAME} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    model.eval()
    print(f"[{ts()}] Model loaded.", flush=True)

    # Process all samples in one pass (concat probe+tuning+test, split afterwards)
    all_idx = np.concatenate([idx_probe, idx_tuning, idx_test])
    all_texts  = [texts[i] for i in all_idx]
    all_labels = labels[all_idx]

    print(f"[{ts()}] Extracting {len(all_texts)} samples × {len(requested)} layers ...",
          flush=True)
    layer_acts = extract_activations(model, tokenizer, all_texts, requested)

    # Split and save
    n_p = len(idx_probe)
    n_t = len(idx_tuning)
    split_ranges = {
        "probe_8k":    (0,        n_p),
        "tuning_100k": (n_p,      n_p + n_t),
        "test_rest":   (n_p + n_t, None),
    }
    lbl_tensors = {
        "probe_8k":    torch.tensor(all_labels[:n_p],        dtype=torch.float32),
        "tuning_100k": torch.tensor(all_labels[n_p:n_p+n_t], dtype=torch.float32),
        "test_rest":   torch.tensor(all_labels[n_p+n_t:],    dtype=torch.float32),
    }

    for layer in requested:
        acts = layer_acts[layer]
        for split_name, (start, end) in split_ranges.items():
            out_path = os.path.join(DATA_DIR, f"gemma_{split_name}_L{layer}.pt")
            torch.save(
                {
                    "activations": acts[start:end].to(torch.float16),
                    "labels":      lbl_tensors[split_name],
                },
                out_path,
            )
            print(
                f"[{ts()}]   L{layer} {split_name}: {acts[start:end].shape} → {out_path}",
                flush=True,
            )

    del model, layer_acts
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[{ts()}] Extraction complete.", flush=True)


if __name__ == "__main__":
    main()
