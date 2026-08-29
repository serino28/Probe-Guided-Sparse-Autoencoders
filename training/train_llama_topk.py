"""
Single-run training script for LLaMA toxicity grid search (TopK SAE).

Usage:
    python -m training.train_llama_topk \
        --layer 17 --beta_class 10.0 --train_samples 80000 --epochs 3 \
        --gpu_id 1

Outputs a JSON metrics line as the last stdout line (for the grid runner to parse).
Base metrics (dense AUROC, base sparse AUROC) are cached to
results/toxicity/base_metrics_llama.json so they are computed only once per layer.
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

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def load_split(data_dir: str, name: str, layer: int, prefix: str = "llama"):
    path = os.path.join(data_dir, f"{prefix}_{name}_L{layer}.pt")
    d = torch.load(path, map_location="cpu", weights_only=False)
    return d["activations"].float(), d["labels"].float()


def compute_base_metrics(layer: int, data_dir: str, sae_dir: str,
                         cache_path: str, device: str,
                         data_prefix: str = "llama",
                         test_split: str = "test_rest") -> dict:
    """
    Compute base metrics (dense AUROC, base-SAE AUROC, L0, R², MSE) once per layer
    and cache them to disk.  Returns the dict for this layer.
    """
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)

    key = str(layer)
    if key in cache:
        return cache[key]

    print(f"[{ts()}] Computing base metrics for L{layer}...", flush=True)
    X_probe, Y_probe = load_split(data_dir, "probe_8k", layer, prefix=data_prefix)
    X_test,  Y_test  = load_split(data_dir, test_split, layer, prefix=data_prefix)

    # Dense AUROC
    clf_dense = train_probe(X_probe, Y_probe)
    probs_dense = clf_dense.predict_proba(X_test.numpy())[:, 1]
    auroc_dense = float(roc_auc_score(Y_test.numpy(), probs_dense))

    # Base-SAE metrics
    sae_path = os.path.join(sae_dir, f"llama_8b_L{layer}_LXR", "sae.pt")
    sae_base = load_sae("llama", layer, sae_path).to(device)
    sae_base.eval()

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
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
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
    parser.add_argument("--beta_class",    type=float, required=True)
    parser.add_argument("--train_samples", type=int,   required=True)
    parser.add_argument("--epochs",        type=int,   default=3)
    parser.add_argument("--gpu_id",        type=int,   default=1)
    parser.add_argument("--data_dir",      type=str,   default="./data_raw/llama")
    parser.add_argument("--data_prefix",   type=str,   default="llama",
                        help="Filename prefix: {prefix}_{split}_L{layer}.pt")
    parser.add_argument("--probe_split",   type=str,   default="probe_8k")
    parser.add_argument("--tuning_split",  type=str,   default="tuning_100k")
    parser.add_argument("--test_split",    type=str,   default="test_rest")
    parser.add_argument("--sae_dir",       type=str,   default="./sae_checkpoints")
    parser.add_argument("--base_metrics_path", type=str,
                        default="./results/toxicity/base_metrics_llama.json")
    parser.add_argument("--ckpt_path", type=str, default=None,
                        help="If set, save the trained SAE checkpoint here")
    args = parser.parse_args()

    device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    print(
        f"[{ts()}] START: LLaMA L{args.layer} β={args.beta_class} "
        f"N={args.train_samples} E={args.epochs} device={device}",
        flush=True,
    )

    # ---- Base metrics (cached) ----
    base = compute_base_metrics(
        args.layer, args.data_dir, args.sae_dir, args.base_metrics_path, device,
        data_prefix=args.data_prefix, test_split=args.test_split,
    )

    # ---- Load data ----
    X_probe, Y_probe         = load_split(args.data_dir, args.probe_split,
                                          args.layer, prefix=args.data_prefix)
    X_tune_full, Y_tune_full = load_split(args.data_dir, args.tuning_split,
                                          args.layer, prefix=args.data_prefix)
    X_test,  Y_test          = load_split(args.data_dir, args.test_split,
                                          args.layer, prefix=args.data_prefix)

    X_ft = X_tune_full[: args.train_samples]
    Y_ft = Y_tune_full[: args.train_samples]
    print(
        f"[{ts()}] Data: probe={len(X_probe)} ft={len(X_ft)} test={len(X_test)}",
        flush=True,
    )

    # ---- Load SAE (fresh copy for each run) ----
    sae_path = os.path.join(args.sae_dir, f"llama_8b_L{args.layer}_LXR", "sae.pt")
    sae = load_sae("llama", args.layer, sae_path).to(device)

    model = TaskGuidedSAE(
        sae, beta_class=args.beta_class, beta_distill=0.0, l1_coeff=0.0
    ).to(device)

    # ---- Training ----
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    loader = DataLoader(TensorDataset(X_ft, Y_ft), batch_size=16, shuffle=True)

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
            f"loss={epoch_loss / len(loader):.4f}",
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

    # ---- Save checkpoint (optional) ----
    if args.ckpt_path:
        os.makedirs(os.path.dirname(args.ckpt_path) or ".", exist_ok=True)
        torch.save(
            {
                "cfg": {
                    "d_in":         model.sae.W_enc.shape[0],
                    "d_sae":        model.sae.W_enc.shape[1],
                    "k":            model.sae.k,
                    "architecture": "topk",
                },
                "state_dict": model.sae.state_dict(),  # W_enc/b_enc/W_dec/b_dec
                "args":    vars(args),
                "metrics": metrics,
            },
            args.ckpt_path,
        )
        print(f"[{ts()}] Checkpoint saved → {args.ckpt_path}", flush=True)

    print(json.dumps(metrics), flush=True)
    print(
        f"[{ts()}] DONE: AUROC={auroc:.4f} R²={r2:.4f} MSE={mse:.6f} L0={l0:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
