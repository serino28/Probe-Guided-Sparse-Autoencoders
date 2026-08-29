"""
Gemma-2-2B sentiment layer sweep via dense probing.

Step 1 — Extraction:
  Extracts probe_8k and test activations for every layer in SWEEP_LAYERS
  (default: 12–25) using a single multi-hook forward pass per batch.
  Saves to data_raw/sentiment_gemma/sweep/sentiment_{split}_L{layer}.pt

Step 2 — Dense probe:
  Trains a logistic regression on probe_8k activations for each layer,
  evaluates on test AUROC, and prints a ranked table.
  Saves selection to results/sentiment/layer_selection_gemma.json

After this script completes, run:
  python -m data.extract_gemma_sentiment --layers <L1> <L2> <L3> <L4> --splits tuning_100k

Usage:
  CUDA_VISIBLE_DEVICES=0 python -m data.gemma_sentiment_layer_sweep
  CUDA_VISIBLE_DEVICES=0 python -m data.gemma_sentiment_layer_sweep --layers 12 13 14 15 16 17 18 19 20 21 22 23 24 25
  CUDA_VISIBLE_DEVICES=0 python -m data.gemma_sentiment_layer_sweep --top_k 4 --force
"""
import argparse
import gc
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

MODEL_NAME   = "google/gemma-2-2b"
SWEEP_LAYERS = list(range(12, 26))   # layers 12–25 inclusive
BATCH_SIZE   = 64
MAX_LENGTH   = 128
IN_DIR       = "./data_raw/sentiment"
OUT_DIR      = "./data_raw/sentiment_gemma/sweep"
RESULTS_DIR  = "./results/sentiment"
LOG_DIR      = "./logs/step8"


def ts():
    return datetime.now().strftime("%H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def load_npz(path: str):
    d = np.load(path, allow_pickle=True)
    texts  = [str(t) for t in d["texts"]]
    labels = torch.tensor(d["labels"].astype(np.float32))
    return texts, labels


def extract_activations(model, tokenizer, texts, layers, desc=""):
    """
    Single forward pass with hooks at all requested layers.
    Returns {layer: Tensor[N, d_in], float16}
    """
    acts = {l: [] for l in layers}

    def make_hook(layer_idx):
        def hook_fn(module, inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            acts[layer_idx].append(hidden[:, -1, :].detach().cpu().to(torch.float16))
        return hook_fn

    hooks = [model.model.layers[l].register_forward_hook(make_hook(l))
             for l in layers]
    model.eval()
    try:
        with torch.no_grad():
            for i in tqdm(range(0, len(texts), BATCH_SIZE),
                          desc=f"  {desc}", ncols=80):
                batch = texts[i : i + BATCH_SIZE]
                enc = tokenizer(batch, return_tensors="pt",
                                padding=True, truncation=True,
                                max_length=MAX_LENGTH)
                enc = {k: v.to(model.device) for k, v in enc.items()}
                model(**enc)
    finally:
        for h in hooks:
            h.remove()

    return {l: torch.cat(acts[l], dim=0) for l in layers}


def run_extraction(layers, force, model, tokenizer):
    os.makedirs(OUT_DIR, exist_ok=True)

    splits = {
        "probe_8k": "split_probe_8k.npz",
        "test":     "split_test.npz",
    }

    extracted = {}   # {split_key: {layer: (X, y)}}
    for split_key, npz_file in splits.items():
        log(f"\n── {split_key} ──")
        npz_path = os.path.join(IN_DIR, npz_file)
        texts, labels = load_npz(npz_path)
        log(f"  N={len(texts)}, pos={int(labels.sum())}, neg={int((1-labels).sum())}")

        # Check which layers still need extraction
        needed = [
            l for l in layers
            if force or not os.path.exists(
                os.path.join(OUT_DIR, f"sentiment_{split_key}_L{l}.pt")
            )
        ]
        cached = [l for l in layers if l not in needed]

        if cached:
            log(f"  Cached layers: {cached}")
        if not needed:
            log(f"  All layers cached, loading from disk")
        else:
            log(f"  Extracting layers: {needed}")
            acts = extract_activations(model, tokenizer, texts, needed,
                                       desc=split_key)
            for layer in needed:
                path = os.path.join(OUT_DIR, f"sentiment_{split_key}_L{layer}.pt")
                torch.save({"activations": acts[layer], "labels": labels}, path)
                log(f"  → {path}  shape={acts[layer].shape}")
            del acts
            gc.collect()

        # Load all (cached + newly extracted)
        extracted[split_key] = {}
        for layer in layers:
            path = os.path.join(OUT_DIR, f"sentiment_{split_key}_L{layer}.pt")
            d = torch.load(path, map_location="cpu", weights_only=False)
            extracted[split_key][layer] = (
                d["activations"].float(),
                d["labels"],
            )

    return extracted


# ---------------------------------------------------------------------------
# Dense probe per layer
# ---------------------------------------------------------------------------

def probe_layer(X_train, y_train, X_test, y_test) -> float:
    """Logistic regression AUROC (with standard scaling)."""
    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(X_train.numpy())
    X_te   = scaler.transform(X_test.numpy())
    clf    = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs",
                                 random_state=42)
    clf.fit(X_tr, y_train.numpy())
    probs  = clf.predict_proba(X_te)[:, 1]
    return float(roc_auc_score(y_test.numpy(), probs))


def run_probes(extracted, layers) -> dict:
    log(f"\n{'─'*50}")
    log("Dense probe AUROC per layer (probe_8k → test)")
    log(f"{'─'*50}")

    results = {}
    for layer in layers:
        X_tr, y_tr = extracted["probe_8k"][layer]
        X_te, y_te = extracted["test"][layer]
        auroc = probe_layer(X_tr, y_tr, X_te, y_te)
        results[layer] = auroc
        log(f"  L{layer:>2}: AUROC = {auroc:.4f}")

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers",  type=int, nargs="+", default=SWEEP_LAYERS)
    parser.add_argument("--top_k",   type=int, default=4,
                        help="Number of top layers to select")
    parser.add_argument("--gpu_id",  type=int, default=0)
    parser.add_argument("--force",   action="store_true")
    parser.add_argument("--probe_only", action="store_true",
                        help="Skip extraction, only run probes on existing files")
    args = parser.parse_args()

    os.makedirs(OUT_DIR,     exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(LOG_DIR,     exist_ok=True)

    device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"

    log("=" * 60)
    log("Gemma-2-2B Sentiment Layer Sweep")
    log(f"Layers  : {args.layers}")
    log(f"Top-K   : {args.top_k}")
    log(f"Device  : {device}")
    log("=" * 60)

    # ---- Load model (skip if probe_only) ----
    if not args.probe_only:
        log(f"Loading {MODEL_NAME} ...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, dtype=torch.bfloat16, device_map=device
        )
        model.eval()
        log("✓ Model loaded")
        extracted = run_extraction(args.layers, args.force, model, tokenizer)
        del model
        torch.cuda.empty_cache()
        gc.collect()
    else:
        log("--probe_only: loading cached activations from disk")
        extracted = {}
        for split_key in ["probe_8k", "test"]:
            extracted[split_key] = {}
            for layer in args.layers:
                path = os.path.join(OUT_DIR, f"sentiment_{split_key}_L{layer}.pt")
                if not os.path.exists(path):
                    raise FileNotFoundError(
                        f"Missing {path} — run without --probe_only first"
                    )
                d = torch.load(path, map_location="cpu", weights_only=False)
                extracted[split_key][layer] = (
                    d["activations"].float(), d["labels"]
                )

    # ---- Dense probes ----
    auroc_per_layer = run_probes(extracted, args.layers)

    # ---- Rank + select ----
    ranked = sorted(auroc_per_layer.items(), key=lambda x: x[1], reverse=True)

    log(f"\n{'─'*50}")
    log(f"Ranking (top layers for sentiment):")
    for i, (layer, auroc) in enumerate(ranked, 1):
        marker = " ◄ selected" if i <= args.top_k else ""
        log(f"  #{i:>2}  L{layer:>2}: {auroc:.4f}{marker}")

    selected = [layer for layer, _ in ranked[: args.top_k]]
    selected_sorted = sorted(selected)
    log(f"\nSelected layers: {selected_sorted}")

    # ---- Save selection ----
    payload = {
        "metadata": {
            "model": "gemma-2-2b",
            "domain": "sentiment",
            "sweep_layers": args.layers,
            "top_k": args.top_k,
            "completed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
        "auroc_per_layer": {str(l): v for l, v in auroc_per_layer.items()},
        "ranked_layers": [l for l, _ in ranked],
        "selected_layers": selected_sorted,
    }
    out_path = os.path.join(RESULTS_DIR, "layer_selection_gemma.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    log(f"\n→ {out_path}")

    log(f"\n{'='*60}")
    log("Layer sweep COMPLETE")
    log(f"Next step: extract tuning_100k for layers {selected_sorted}")
    log(f"  CUDA_VISIBLE_DEVICES=0 python -m data.extract_gemma_sentiment \\")
    log(f"    --layers {' '.join(str(l) for l in selected_sorted)} --splits tuning_100k")
    log("=" * 60)


if __name__ == "__main__":
    main()
