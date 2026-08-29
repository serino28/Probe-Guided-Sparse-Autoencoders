"""
Gemma-2-2B β=0 training for a single layer (Step 4).

β=0 means beta_class=0 → loss = MSE only (pure reconstruction fine-tuning).
This is the ablation condition: same data, same epochs as ProbeSAE, but no BCE.

Saves checkpoint to:
    models/toxicity/gemma/gemma_L{layer}_B0.0_N{samples}_E{epochs}.pt

Outputs a JSON metrics line as the last stdout line.

Usage:
    python -m training.train_gemma_beta0 --layer 16 --gpu_id 0
"""
import argparse
import json
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from probesae.models.load_sae import load_sae
from probesae.models.task_guided_sae import TaskGuidedSAE
from probesae.eval_utils import (
    compute_l0, compute_mse, compute_r2,
    eval_probe_auroc, get_reconstructions, get_z_sparse, train_probe,
)
from sklearn.metrics import roc_auc_score

# ---- Config matching existing ProbeSAE checkpoints ----
TRAIN_SAMPLES = 100000
EPOCHS        = 5
BETA_CLASS    = 0.0          # MSE only
LEARNING_RATE = 5e-5
BATCH_SIZE    = 32

DATA_DIR   = "./data_raw/gemma"
SAE_DIR    = "./sae_checkpoints"
MODELS_DIR = "./models/toxicity/gemma"
BASE_METRICS_PATH = "./results/toxicity/base_metrics_gemma.json"

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ts():
    return datetime.now().strftime("%H:%M:%S")


def load_split(layer: int, name: str):
    path = os.path.join(DATA_DIR, f"gemma_{name}_L{layer}.pt")
    d = torch.load(path, map_location="cpu", weights_only=False)
    return d["activations"].float(), d["labels"].float()


def compute_base_metrics(layer: int, device: str) -> dict:
    """Compute and cache base-SAE metrics for this layer."""
    cache = {}
    if os.path.exists(BASE_METRICS_PATH):
        with open(BASE_METRICS_PATH) as f:
            cache = json.load(f)

    key = str(layer)
    if key in cache:
        return cache[key]

    print(f"[{ts()}] Computing base metrics for Gemma L{layer}...", flush=True)
    X_probe, Y_probe = load_split(layer, "probe_8k")
    X_test,  Y_test  = load_split(layer, "test_rest")

    # Dense AUROC
    clf = train_probe(X_probe, Y_probe)
    probs = clf.predict_proba(X_test.numpy())[:, 1]
    auroc_dense = float(roc_auc_score(Y_test.numpy(), probs))

    # Base SAE metrics
    sae_path = os.path.join(SAE_DIR, f"gemma_2b_L{layer}", "sae.pt")
    sae_base = load_sae("gemma", layer, sae_path).to(device)

    z_probe = get_z_sparse(sae_base, X_probe, device=device)
    z_test  = get_z_sparse(sae_base, X_test,  device=device)
    auroc_base = eval_probe_auroc(z_probe, Y_probe, z_test, Y_test)

    x_recon = get_reconstructions(sae_base, X_test, device=device)
    l0_base  = compute_l0(z_test)
    r2_base  = compute_r2(X_test, x_recon)
    mse_base = compute_mse(X_test, x_recon)

    sae_base.cpu()
    del sae_base
    torch.cuda.empty_cache()

    entry = {
        "auroc_dense":       auroc_dense,
        "auroc_base_sparse": auroc_base,
        "l0_base":           l0_base,
        "r2_base":           r2_base,
        "mse_base":          mse_base,
    }
    cache[key] = entry
    os.makedirs(os.path.dirname(BASE_METRICS_PATH), exist_ok=True)
    with open(BASE_METRICS_PATH, "w") as f:
        json.dump(cache, f, indent=2)
    print(
        f"[{ts()}] Base L{layer}: auroc_dense={auroc_dense:.4f} "
        f"auroc_base={auroc_base:.4f} l0={l0_base:.1f}",
        flush=True,
    )
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer",         type=int,   required=True)
    parser.add_argument("--train_samples", type=int,   default=TRAIN_SAMPLES)
    parser.add_argument("--epochs",        type=int,   default=EPOCHS)
    parser.add_argument("--gpu_id",        type=int,   default=0)
    args = parser.parse_args()

    device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    print(
        f"[{ts()}] START: Gemma L{args.layer} β=0 N={args.train_samples} "
        f"E={args.epochs}  device={device}",
        flush=True,
    )

    # ---- Base metrics ----
    base = compute_base_metrics(args.layer, device)

    # ---- Load data ----
    X_probe, Y_probe         = load_split(args.layer, "probe_8k")
    X_tune_full, Y_tune_full = load_split(args.layer, "tuning_100k")
    X_test,  Y_test          = load_split(args.layer, "test_rest")
    X_ft = X_tune_full[: args.train_samples]
    Y_ft = Y_tune_full[: args.train_samples]
    print(
        f"[{ts()}] Data: probe={len(X_probe)} ft={len(X_ft)} test={len(X_test)}",
        flush=True,
    )

    # ---- Load SAE ----
    sae_path = os.path.join(SAE_DIR, f"gemma_2b_L{args.layer}", "sae.pt")
    sae = load_sae("gemma", args.layer, sae_path).to(device)

    # β=0: wrap with TaskGuidedSAE but BCE weight is 0
    model = TaskGuidedSAE(
        sae, beta_class=BETA_CLASS, beta_distill=0.0, l1_coeff=0.0
    ).to(device)

    # ---- Training ----
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    loader = DataLoader(TensorDataset(X_ft, Y_ft), batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            out = model(x_batch, y_batch)
            out["loss_internal"].backward()
            optimizer.step()
            epoch_loss += out["loss_internal"].item()
        print(
            f"[{ts()}] Epoch {epoch + 1}/{args.epochs} "
            f"loss={epoch_loss / len(loader):.6f}",
            flush=True,
        )

    # ---- Evaluation ----
    model.eval()
    z_probe = get_z_sparse(model.sae, X_probe, device=device)
    z_test  = get_z_sparse(model.sae, X_test,  device=device)
    auroc   = eval_probe_auroc(z_probe, Y_probe, z_test, Y_test)

    x_recon = get_reconstructions(model.sae, X_test, device=device)
    l0  = compute_l0(z_test)
    r2  = compute_r2(X_test, x_recon)
    mse = compute_mse(X_test, x_recon)

    metrics = {
        "layer":             args.layer,
        "beta_class":        BETA_CLASS,
        "train_samples":     args.train_samples,
        "epochs":            args.epochs,
        "auroc":             auroc,
        "r2":                r2,
        "mse":               mse,
        "l0":                l0,
        "auroc_base_sparse": base["auroc_base_sparse"],
        "auroc_dense":       base["auroc_dense"],
    }

    # ---- Save checkpoint ----
    os.makedirs(MODELS_DIR, exist_ok=True)
    ckpt_path = os.path.join(
        MODELS_DIR,
        f"gemma_L{args.layer}_B0.0_N{args.train_samples}_E{args.epochs}.pt",
    )
    torch.save(
        {
            "model_state": model.state_dict(),
            "sae_cfg":     vars(model.sae.cfg) if hasattr(model.sae, "cfg") else {},
            "args":        vars(args),
            "metrics":     metrics,
        },
        ckpt_path,
    )

    print(json.dumps(metrics), flush=True)
    print(
        f"[{ts()}] DONE: AUROC={auroc:.4f} R²={r2:.4f} MSE={mse:.6f} "
        f"L0={l0:.1f}  saved→{ckpt_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
