#!/usr/bin/env python3
"""
Prepare LLaMA activations for ALL target layers in a single forward pass.

Downloads LlamaScope TopK SAE checkpoints (correctly, without forcing JumpReLU)
and extracts last-token activations for layers L16, L17, L18, L19 simultaneously.

Usage:
    # GPU 1 (free), all layers
    CUDA_VISIBLE_DEVICES=1 python ablation_beta0/prepare_llama_multilayer.py

    # Specific layers only
    CUDA_VISIBLE_DEVICES=1 python ablation_beta0/prepare_llama_multilayer.py --layers 17 18 19

    # Skip SAE download (activations only)
    CUDA_VISIBLE_DEVICES=1 python ablation_beta0/prepare_llama_multilayer.py --skip_sae

Output (per layer):
    ./data/llama/llama_probe_8k_L{layer}.pt
    ./data/llama/llama_tuning_100k_L{layer}.pt
    ./data/llama/llama_test_rest_L{layer}.pt
    ./sae_checkpoints/llama_8b_L{layer}_LXR/sae.pt   (TopK, correct)
"""

import torch
import numpy as np
import os
import json
import argparse
import gc
from datetime import datetime
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAME = "meta-llama/Llama-3.1-8B"
TARGET_LAYERS = [16, 17, 18, 19]
BATCH_SIZE = 32


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ==================== SAE DOWNLOAD (TOPK — CORRECT) ====================

def download_llama_sae_topk(layer: int):
    """
    Download LlamaScope TopK SAE checkpoint and save it with the CORRECT
    architecture tag ('topk'), preserving the original key names from the
    safetensors file without any remapping.

    The saved checkpoint format is:
        {
            'cfg':        dict with d_in, d_sae, k, architecture='topk', ...
            'state_dict': {encoder.weight, encoder.bias,
                           decoder.weight, decoder.bias}
        }
    """
    save_dir = f"./sae_checkpoints/llama_8b_L{layer}_LXR"
    save_path = os.path.join(save_dir, "sae.pt")

    if os.path.exists(save_path):
        # Re-check: if old checkpoint has wrong architecture, re-download
        ckpt = torch.load(save_path, map_location="cpu", weights_only=False)
        if ckpt.get("architecture") == "topk" or ckpt.get("cfg", {}).get("architecture") == "topk":
            log(f"  ✓ Correct TopK checkpoint already exists: {save_path}")
            return
        else:
            log(f"  ⚠ Found checkpoint with wrong architecture — re-downloading L{layer}")

    log(f"  Downloading LlamaScope TopK SAE for layer {layer}...")
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    repo_id = "OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x"
    subfolder = f"Llama3_1-8B-Base-L{layer}R-8x"

    # --- Config (d_in, d_sae from lm_config.json) ---
    cfg_path = hf_hub_download(
        repo_id=repo_id, subfolder=subfolder, filename="lm_config.json"
    )
    with open(cfg_path, "r") as f:
        raw_cfg = json.load(f)

    d_in  = raw_cfg.get("hidden_size", 4096)
    d_sae = raw_cfg.get("dict_size", raw_cfg.get("intermediate_size", d_in * 8))

    # --- TopK k value from hyperparams.json (NOT lm_config.json) ---
    k = None
    try:
        hp_path = hf_hub_download(
            repo_id=repo_id, subfolder=subfolder, filename="hyperparams.json"
        )
        with open(hp_path, "r") as f:
            hp = json.load(f)
        k = hp.get("top_k", hp.get("k", None))
        if k is not None:
            log(f"  ✓ k={k} from hyperparams.json")
    except Exception:
        pass

    if k is None:
        # Also try lm_config.json as fallback
        k = raw_cfg.get("top_k", raw_cfg.get("k", None))

    if k is None:
        k = 50
        log(f"  ⚠ top_k not found in hyperparams.json or lm_config.json — using default k={k}")

    cfg = {
        "architecture": "topk",
        "d_in": d_in,
        "d_sae": d_sae,
        "k": k,
        "model_name": MODEL_NAME,
        "hook_name": f"blocks.{layer}.hook_resid_post",
        "layer": layer,
    }

    # --- Weights (original key names preserved) ---
    weights_path = hf_hub_download(
        repo_id=repo_id,
        subfolder=f"{subfolder}/checkpoints",
        filename="final.safetensors",
    )
    state_dict = load_file(weights_path)
    log(f"  Checkpoint keys: {list(state_dict.keys())}")

    os.makedirs(save_dir, exist_ok=True)
    torch.save(
        {"cfg": cfg, "state_dict": {k_: v.clone() for k_, v in state_dict.items()},
         "architecture": "topk"},
        save_path,
    )
    log(f"  ✓ Saved TopK checkpoint: {save_path}")


# ==================== DATA PREPARATION ====================

def load_and_split_toxigen(splits_path="./data/splits_metadata.npz"):
    """
    Load ToxiGen texts and retrieve split indices.

    Priority:
      1. Load pre-saved split indices from splits_metadata.npz  ← EXACT same splits
         as all other experiments in the pipeline.
      2. Fall back to recomputing with seed=42 if file not found.

    IMPORTANT: always use option 1 to guarantee that probe/tuning/test sets
    are identical across Gemma, LLaMA L16, and the new LLaMA L17-L19 runs.
    """
    log("Loading ToxiGen dataset...")
    dataset = load_dataset("toxigen/toxigen-data", name="train", split="train")
    dataset = dataset.filter(
        lambda x: x["generation"] is not None and len(x["generation"]) > 0
    )
    dataset = dataset.shuffle(seed=SEED)

    texts  = [str(x) for x in dataset["generation"]]
    labels = np.array([int(x) for x in dataset["prompt_label"]])

    log(f"Loaded {len(texts)} samples ({np.sum(labels==1)} toxic, {np.sum(labels==0)} safe)")

    # --- Option 1: load saved indices ---
    if os.path.exists(splits_path):
        log(f"✓ Loading split indices from {splits_path}")
        splits = np.load(splits_path)
        idx_probe  = splits["idx_probe"]
        idx_tuning = splits["idx_tuning"]
        idx_test   = splits["idx_test"]
        log(f"  Splits loaded: probe={len(idx_probe)}, "
            f"tuning={len(idx_tuning)}, test={len(idx_test)}")
    else:
        # --- Option 2: recompute (fallback, seed=42) ---
        log(f"⚠ splits_metadata.npz not found at {splits_path} — recomputing (seed={SEED})")
        log("  WARNING: verify these indices match the original pipeline before using results!")
        indices = np.arange(len(labels))
        pos_idx = indices[labels == 1]
        neg_idx = indices[labels == 0]

        idx_probe = np.concatenate([pos_idx[:4000], neg_idx[:4000]])
        np.random.seed(SEED)
        np.random.shuffle(idx_probe)

        used_mask = np.zeros(len(labels), dtype=bool)
        used_mask[idx_probe] = True
        remaining = indices[~used_mask]

        rem_pos = remaining[labels[remaining] == 1]
        rem_neg = remaining[labels[remaining] == 0]
        limit   = min(50000, len(rem_pos), len(rem_neg))
        idx_tuning = np.concatenate([rem_pos[:limit], rem_neg[:limit]])
        np.random.seed(SEED)
        np.random.shuffle(idx_tuning)
        used_mask[idx_tuning] = True
        idx_test = indices[~used_mask]

        log(f"  Splits recomputed: probe={len(idx_probe)}, "
            f"tuning={len(idx_tuning)}, test={len(idx_test)}")

        # Save for future runs
        os.makedirs(os.path.dirname(splits_path), exist_ok=True)
        np.savez(splits_path,
                 idx_probe=idx_probe,
                 idx_tuning=idx_tuning,
                 idx_test=idx_test)
        log(f"  ✓ Saved {splits_path} — future runs will load from here")

    # --- Cross-check against existing L16 data (sanity check) ---
    l16_probe_path = "./data/llama/llama_probe_8k_L16.pt"
    if os.path.exists(l16_probe_path):
        l16 = torch.load(l16_probe_path, map_location="cpu", weights_only=False)
        expected_labels = l16["labels"].numpy()
        computed_labels = labels[idx_probe].astype(np.int64)

        if len(expected_labels) != len(computed_labels):
            raise RuntimeError(
                f"SPLIT MISMATCH: L16 probe has {len(expected_labels)} samples, "
                f"recomputed has {len(computed_labels)}. "
                f"Splits are NOT aligned — do NOT proceed."
            )
        if not np.array_equal(expected_labels, computed_labels):
            n_diff = np.sum(expected_labels != computed_labels)
            raise RuntimeError(
                f"SPLIT MISMATCH: {n_diff}/{len(expected_labels)} label mismatches "
                f"between L16 probe and recomputed probe. "
                f"ToxiGen dataset may have changed — do NOT proceed."
            )
        log("  ✓ Cross-check passed: recomputed splits match existing L16 data exactly")
    else:
        log("  ⚠ L16 probe not found — cannot cross-check splits (proceeding anyway)")

    return texts, labels, idx_probe, idx_tuning, idx_test


def extract_activations_multilayer(model, tokenizer, texts, target_layers, batch_size=32):
    """
    Single forward pass — capture last-token activations for ALL target layers
    simultaneously using parallel hooks.

    Returns:
        dict[int, Tensor]  — layer → float32 activations, shape [N, d_model]
    """
    all_acts = {layer: [] for layer in target_layers}

    for i in tqdm(range(0, len(texts), batch_size), desc="Extracting (multi-layer)"):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(
            batch, return_tensors="pt", truncation=True,
            max_length=128, padding=True
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        # Register one hook per target layer
        captured = {layer: None for layer in target_layers}
        hooks = []

        for layer in target_layers:
            def make_hook(l):
                def hook_fn(module, inp, out):
                    hidden = out[0] if isinstance(out, tuple) else out
                    captured[l] = hidden[:, -1, :].detach().cpu().float()
                return hook_fn
            hooks.append(
                model.model.layers[layer].register_forward_hook(make_hook(layer))
            )

        with torch.no_grad():
            model(**inputs)

        for h in hooks:
            h.remove()

        for layer in target_layers:
            all_acts[layer].append(captured[layer])

    return {layer: torch.cat(all_acts[layer], dim=0) for layer in target_layers}


def save_splits(acts_all_layers, all_labels, n_probe, n_tuning,
                target_layers, out_dir, prefix):
    """Save probe / tuning / test splits for every layer."""
    os.makedirs(out_dir, exist_ok=True)

    for layer in target_layers:
        acts = acts_all_layers[layer]

        acts_probe  = acts[:n_probe].to(torch.float16)
        labs_probe  = torch.tensor(all_labels[:n_probe], dtype=torch.long)

        acts_tuning = acts[n_probe : n_probe + n_tuning].to(torch.float16)
        labs_tuning = torch.tensor(all_labels[n_probe : n_probe + n_tuning], dtype=torch.long)

        acts_test   = acts[n_probe + n_tuning :].to(torch.float16)
        labs_test   = torch.tensor(all_labels[n_probe + n_tuning :], dtype=torch.long)

        for tag, a, l in [
            (f"{prefix}_probe_8k_L{layer}.pt",       acts_probe,  labs_probe),
            (f"{prefix}_tuning_100k_L{layer}.pt",    acts_tuning, labs_tuning),
            (f"{prefix}_test_rest_L{layer}.pt",      acts_test,   labs_test),
        ]:
            path = os.path.join(out_dir, tag)
            torch.save({"activations": a, "labels": l}, path)
            log(f"  ✓ Saved {path}  ({len(a)} samples, shape {tuple(a.shape)})")


# ==================== MAIN ====================

def main():
    parser = argparse.ArgumentParser(description="Multi-layer LLaMA activation extraction")
    parser.add_argument("--layers", nargs="+", type=int, default=TARGET_LAYERS,
                        help="Layers to extract (default: 16 17 18 19)")
    parser.add_argument("--skip_sae",   action="store_true",
                        help="Skip SAE download (activations only)")
    parser.add_argument("--skip_acts",  action="store_true",
                        help="Skip activation extraction (SAE download only)")
    parser.add_argument("--out_dir",    default="./data/llama")
    args = parser.parse_args()

    log("=" * 60)
    log("LLaMA Multi-Layer Preparation")
    log(f"Model:   {MODEL_NAME}")
    log(f"Layers:  {args.layers}")
    log(f"Device:  {DEVICE}")
    log("=" * 60)

    # --- Step 1: Download TopK SAE checkpoints ---
    if not args.skip_sae:
        log("\n[1/3] Downloading LlamaScope TopK SAE checkpoints...")
        for layer in args.layers:
            # Skip L16 if already downloaded correctly (likely already done)
            download_llama_sae_topk(layer)
    else:
        log("\n[1/3] Skipping SAE download (--skip_sae)")

    if args.skip_acts:
        log("\n[2/3] Skipping activation extraction (--skip_acts)")
        log("\nDone.")
        return

    # --- Step 2: Load ToxiGen splits ---
    log("\n[2/3] Loading ToxiGen dataset and computing splits...")
    texts, labels, idx_probe, idx_tuning, idx_test = load_and_split_toxigen()

    all_indices  = np.concatenate([idx_probe, idx_tuning, idx_test])
    all_texts    = [texts[i] for i in all_indices]
    all_labels   = labels[all_indices]
    n_probe      = len(idx_probe)
    n_tuning     = len(idx_tuning)

    log(f"Total samples to encode: {len(all_texts)}")

    # --- Step 3: Load LLaMA and extract activations for all layers at once ---
    log(f"\n[3/3] Loading {MODEL_NAME}...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16)
    model.to(DEVICE)
    model.eval()
    log(f"  ✓ Model loaded on {DEVICE}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    log(f"Extracting activations for layers {args.layers} (single forward pass)...")
    acts_all = extract_activations_multilayer(
        model, tokenizer, all_texts, args.layers, batch_size=BATCH_SIZE
    )

    del model
    torch.cuda.empty_cache()
    gc.collect()
    log("  ✓ LLaMA unloaded")

    # --- Step 4: Save splits for every layer ---
    log("Saving splits...")
    save_splits(acts_all, all_labels, n_probe, n_tuning,
                args.layers, args.out_dir, prefix="llama")

    log("\n" + "=" * 60)
    log("ALL DONE")
    log(f"Layers prepared: {args.layers}")
    log(f"Output dir:      {args.out_dir}")
    log("=" * 60)


if __name__ == "__main__":
    main()
