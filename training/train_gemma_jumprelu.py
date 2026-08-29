"""
Single-run training script for Gemma-2-2B JumpReLU SAE (any domain, any β).

Works for toxicity, sentiment, or any binary classification task where
pre-extracted activations are available as {data_dir}/{prefix}_{split}_L{layer}.pt

Checkpoint format (TaskGuidedSAE wrapper):
    {
        "sae_cfg":      dict (from JumpReLUSAEConfig),
        "model_state":  {sae.W_enc, sae.b_enc, sae.W_dec, sae.b_dec,
                         sae.threshold, sparse_probe.weight, sparse_probe.bias},
        "args":         vars(args),
        "metrics":      {auroc, r2, mse, l0, ...}
    }

Outputs a JSON metrics line as the last stdout line (for grid runners to parse).

Usage:
    python -m training.train_gemma_jumprelu \
        --layer 22 --beta_class 5.0 --train_samples 100000 --epochs 3 \
        --data_dir ./data_raw/sentiment_gemma --data_prefix sentiment \
        --probe_split probe_8k --tuning_split tuning_100k --test_split test \
        --gpu_id 0 --ckpt_path ./models/sentiment/gemma/gemma_L22_B5.0_N100000_E3.pt
"""
import argparse
import json
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from probesae.models.load_sae import load_sae
from probesae.models.task_guided_sae import TaskGuidedSAE
from probesae.eval_utils import (
    compute_l0, compute_mse, compute_r2,
    eval_probe_auroc, get_reconstructions, get_z_sparse, train_probe,
)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

SAE_DIR = "./sae_checkpoints"


def ts():
    return datetime.now().strftime("%H:%M:%S")


def load_split(data_dir: str, prefix: str, split: str, layer: int):
    path = os.path.join(data_dir, f"{prefix}_{split}_L{layer}.pt")
    d = torch.load(path, map_location="cpu", weights_only=False)
    return d["activations"].float(), d["labels"].float()


def compute_base_metrics(layer: int, data_dir: str, prefix: str,
                         probe_split: str, test_split: str,
                         cache_path: str, device: str) -> dict:
    """Compute base (unmodified GemmaScope SAE) metrics, cache to disk."""
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)
    key = str(layer)
    if key in cache:
        return cache[key]

    print(f"[{ts()}] Computing base metrics for L{layer}...", flush=True)
    X_probe, Y_probe = load_split(data_dir, prefix, probe_split, layer)
    X_test,  Y_test  = load_split(data_dir, prefix, test_split, layer)

    # Dense AUROC
    clf = train_probe(X_probe, Y_probe)
    probs_dense = clf.predict_proba(X_test.numpy())[:, 1]
    auroc_dense = float(roc_auc_score(Y_test.numpy(), probs_dense))

    sae_path = os.path.join(SAE_DIR, f"gemma_2b_L{layer}", "sae.pt")
    sae_base = load_sae("gemma", layer, sae_path).to(device)
    sae_base.eval()

    z_probe = get_z_sparse(sae_base, X_probe, device=device)
    z_test  = get_z_sparse(sae_base, X_test,  device=device)
    auroc_base = eval_probe_auroc(z_probe, Y_probe, z_test, Y_test)

    x_recon   = get_reconstructions(sae_base, X_test, device=device)
    l0_base   = compute_l0(z_test)
    r2_base   = compute_r2(X_test, x_recon)
    mse_base  = compute_mse(X_test, x_recon)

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
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(cache, f, indent=2)
    print(f"[{ts()}] Base L{layer}: auroc_dense={auroc_dense:.4f} "
          f"auroc_base={auroc_base:.4f} l0={l0_base:.1f}", flush=True)
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer",          type=int,   required=True)
    parser.add_argument("--beta_class",     type=float, required=True)
    parser.add_argument("--train_samples",  type=int,   required=True)
    parser.add_argument("--epochs",         type=int,   default=3)
    parser.add_argument("--lr",             type=float, default=5e-5)
    parser.add_argument("--batch_size",     type=int,   default=32)
    parser.add_argument("--gpu_id",         type=int,   default=0)
    # Data config
    parser.add_argument("--data_dir",       type=str,
                        default="./data_raw/sentiment_gemma")
    parser.add_argument("--data_prefix",    type=str,   default="sentiment")
    parser.add_argument("--probe_split",    type=str,   default="probe_8k")
    parser.add_argument("--tuning_split",   type=str,   default="tuning_100k")
    parser.add_argument("--test_split",     type=str,   default="test")
    # Output config
    parser.add_argument("--base_metrics_path", type=str, default=None,
                        help="Path to base metrics JSON cache. "
                             "Default: results/{domain}/base_metrics_gemma.json")
    parser.add_argument("--domain",         type=str,   default="sentiment")
    parser.add_argument("--ckpt_path",      type=str,   default=None)
    args = parser.parse_args()

    device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"

    base_metrics_path = args.base_metrics_path or \
        f"./results/{args.domain}/base_metrics_gemma.json"

    print(f"[{ts()}] START: Gemma L{args.layer} β={args.beta_class} "
          f"N={args.train_samples} E={args.epochs} device={device}", flush=True)

    # ---- Base metrics ----
    base = compute_base_metrics(
        args.layer, args.data_dir, args.data_prefix,
        args.probe_split, args.test_split,
        base_metrics_path, device,
    )

    # ---- Load data ----
    X_probe, Y_probe         = load_split(args.data_dir, args.data_prefix,
                                          args.probe_split, args.layer)
    X_tune_full, Y_tune_full = load_split(args.data_dir, args.data_prefix,
                                          args.tuning_split, args.layer)
    X_test,  Y_test          = load_split(args.data_dir, args.data_prefix,
                                          args.test_split,   args.layer)

    X_ft = X_tune_full[: args.train_samples]
    Y_ft = Y_tune_full[: args.train_samples]
    print(f"[{ts()}] Data: probe={len(X_probe)} ft={len(X_ft)} "
          f"test={len(X_test)}", flush=True)

    # ---- Load SAE ----
    sae_path = os.path.join(SAE_DIR, f"gemma_2b_L{args.layer}", "sae.pt")
    sae = load_sae("gemma", args.layer, sae_path).to(device)

    model = TaskGuidedSAE(
        sae, beta_class=args.beta_class, beta_distill=0.0, l1_coeff=0.0
    ).to(device)

    # ---- Training ----
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader    = DataLoader(TensorDataset(X_ft, Y_ft),
                           batch_size=args.batch_size, shuffle=True)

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
        print(f"[{ts()}] Epoch {epoch+1}/{args.epochs} "
              f"loss={epoch_loss/len(loader):.6f}", flush=True)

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
        "beta_class":        args.beta_class,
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
    if args.ckpt_path:
        os.makedirs(os.path.dirname(args.ckpt_path) or ".", exist_ok=True)
        from sae_lens import SAEConfig
        torch.save(
            {
                "sae_cfg":     model.sae.cfg.to_dict()
                               if hasattr(model.sae.cfg, "to_dict")
                               else vars(model.sae.cfg),
                "model_state": model.state_dict(),
                "args":        vars(args),
                "metrics":     metrics,
            },
            args.ckpt_path,
        )
        print(f"[{ts()}] Checkpoint → {args.ckpt_path}", flush=True)

    print(json.dumps(metrics), flush=True)
    print(f"[{ts()}] DONE: AUROC={auroc:.4f} R²={r2:.4f} "
          f"MSE={mse:.6f} L0={l0:.1f}", flush=True)


if __name__ == "__main__":
    main()
