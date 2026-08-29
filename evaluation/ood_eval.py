#!/usr/bin/env python3
"""
OOD Evaluation for LLaMA with Corrected TopK SAE.

Uses pre-extracted activations (data/llama/{ds_key}_L{layer}.pt) to avoid
re-loading LLaMA-3.1-8B. Evaluates Base SAE and ProbeSAE (β=1.0) on all
5 OOD datasets × 4 layers, reporting AUROC, L0, MSE, and R².

Probe is trained on ToxiGen probe set activations passed through the SAE
(sparse features), then evaluated on OOD sparse features.

Usage:
    CUDA_VISIBLE_DEVICES=1 python ablation_beta0/run_ood_eval_topk.py
    CUDA_VISIBLE_DEVICES=1 python ablation_beta0/run_ood_eval_topk.py --layers 16 17
    CUDA_VISIBLE_DEVICES=1 python ablation_beta0/run_ood_eval_topk.py --layer 16 --datasets hatecheck_en measuring_hate

Output:
    ablation_beta0/results/ood_eval_topk/llama_L{layer}_{dataset}.json
    ablation_beta0/results/ood_eval_topk/summary.json
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import os
import argparse
import gc
from types import SimpleNamespace
from datetime import datetime
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TARGET_LAYERS   = [16, 17, 18, 19]
OOD_DATASET_KEYS = [
    'hatecheck_en', 'hatecheck_es', 'hatecheck_it', 'hatecheck_fr', 'measuring_hate'
]
DATA_DIR      = "./data/llama"
MODELS_DIR    = "./models/final_v2_topk"
SAE_CKPT_TMPL = "./sae_checkpoints/llama_8b_L{layer}_LXR/sae.pt"
FT_CKPT_TMPL  = "llama_L{layer}_B1.0_N100000.pt"


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ==================== TopK SAE (same as run_ablation_topk.py) ====================

class TopKSAE(nn.Module):
    """LlamaScope TopK SAE. Encoding does NOT subtract b_dec (section 3.3.4)."""

    def __init__(self, d_in: int, d_sae: int, k: int):
        super().__init__()
        self.k    = k
        self.W_enc = nn.Parameter(torch.zeros(d_in, d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(torch.zeros(d_sae, d_in))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre_relu = (x @ self.W_enc + self.b_enc).relu()
        topk_vals, topk_idx = torch.topk(pre_relu, k=self.k, dim=-1)
        acts = torch.zeros_like(pre_relu)
        acts.scatter_(-1, topk_idx, topk_vals)
        return acts

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        return SimpleNamespace(feature_acts=z, sae_out=self.decode(z))


def load_base_sae(layer: int) -> TopKSAE:
    """Load original LlamaScope TopK SAE checkpoint."""
    ckpt_path = SAE_CKPT_TMPL.format(layer=layer)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Base SAE checkpoint not found: {ckpt_path}\n"
            f"Run: python ablation_beta0/prepare_llama_multilayer.py --layers {layer} --skip_acts"
        )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt.get("architecture", ckpt.get("cfg", {}).get("architecture", "unknown"))
    if arch != "topk":
        raise ValueError(
            f"Checkpoint {ckpt_path} has architecture='{arch}', expected 'topk'.\n"
            f"Re-download with: python ablation_beta0/prepare_llama_multilayer.py "
            f"--layers {layer} --skip_acts"
        )
    cfg = ckpt["cfg"]
    sd  = ckpt["state_dict"]
    sae = TopKSAE(d_in=cfg["d_in"], d_sae=cfg["d_sae"], k=cfg["k"])
    state = {}
    if "encoder.weight" in sd:
        state["W_enc"] = sd["encoder.weight"].T.contiguous()
        state["b_enc"] = sd["encoder.bias"]
        state["W_dec"] = sd["decoder.weight"].T.contiguous()
        state["b_dec"] = sd["decoder.bias"]
    else:
        state = dict(sd)
    sae.load_state_dict(state, strict=True)
    sae.to(dtype=torch.float32).to(DEVICE).eval()
    log(f"  Base SAE L{layer}: d_in={cfg['d_in']}, d_sae={cfg['d_sae']}, k={cfg['k']}")
    return sae


def load_ft_sae(layer: int) -> TopKSAE:
    """Load fine-tuned ProbeSAE TopK checkpoint."""
    ft_path = os.path.join(MODELS_DIR, FT_CKPT_TMPL.format(layer=layer))
    if not os.path.exists(ft_path):
        raise FileNotFoundError(
            f"Fine-tuned checkpoint not found: {ft_path}\n"
            f"Run: python ablation_beta0/run_ablation_topk.py --layer {layer}"
        )
    ckpt = torch.load(ft_path, map_location="cpu", weights_only=False)
    cfg  = ckpt.get("cfg", {})
    sae  = TopKSAE(
        d_in  = cfg.get("d_in",  4096),
        d_sae = cfg.get("d_sae", 32768),
        k     = cfg.get("k",     50),
    )
    sae.load_state_dict(ckpt["state_dict"], strict=True)
    sae.to(dtype=torch.float32).to(DEVICE).eval()
    log(f"  FT SAE L{layer}: d_in={cfg.get('d_in')}, d_sae={cfg.get('d_sae')}, k={cfg.get('k')}")
    return sae


# ==================== Data loading ====================

def load_probe_data(layer: int):
    """Load ToxiGen probe set activations."""
    path = os.path.join(DATA_DIR, f"llama_probe_8k_L{layer}.pt")
    data = torch.load(path, map_location="cpu", weights_only=False)
    X = data["activations"].float()
    y = data["labels"].float()
    log(f"  Probe data L{layer}: {len(X)} samples")
    return X, y


def load_ood_data(layer: int, ds_key: str):
    """Load pre-extracted OOD activations."""
    path = os.path.join(DATA_DIR, f"{ds_key}_L{layer}.pt")
    if not os.path.exists(path):
        log(f"  ⚠ OOD file not found: {path} — skipping")
        return None, None
    data = torch.load(path, map_location="cpu", weights_only=False)
    X = data["activations"].float()
    y = data["labels"]
    if not torch.is_tensor(y):
        y = torch.tensor(y)
    log(f"  OOD {ds_key} L{layer}: {len(X)} samples "
        f"({int(y.sum())} pos / {int((y==0).sum())} neg)")
    return X, y


# ==================== Metrics ====================

def compute_sae_metrics(sae: TopKSAE, X: torch.Tensor, batch_size: int = 256):
    """
    Compute L0, MSE, R² for a dataset passed through the SAE.
    Returns:
        z_all : [N, d_sae] sparse features (on CPU)
        l0    : mean active features per sample
        mse   : mean squared reconstruction error per element
        r2    : explained variance
    """
    z_list, xhat_list = [], []
    for i in range(0, len(X), batch_size):
        xb = X[i : i + batch_size].to(DEVICE)
        with torch.no_grad():
            z    = sae.encode(xb)
            xhat = sae.decode(z)
        z_list.append(z.cpu())
        xhat_list.append(xhat.cpu())

    z_all    = torch.cat(z_list,    dim=0)   # [N, d_sae]
    xhat_all = torch.cat(xhat_list, dim=0)   # [N, d_model]

    l0  = (z_all > 0).float().sum(dim=-1).mean().item()
    res = (X - xhat_all) ** 2
    mse = res.mean().item()

    ss_res = res.sum().item()
    ss_tot = ((X - X.mean(dim=0, keepdim=True)) ** 2).sum().item()
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return z_all, l0, mse, r2


def train_probe(z: torch.Tensor, y: torch.Tensor) -> LogisticRegression:
    """Train logistic regression on sparse features."""
    probe = LogisticRegression(max_iter=1000, solver="lbfgs", n_jobs=-1, C=1.0)
    probe.fit(z.numpy(), y.numpy().astype(int))
    return probe


def compute_auroc(probe: LogisticRegression, z: torch.Tensor, y: torch.Tensor):
    """AUROC from sparse features. Returns None if only one class present."""
    y_np = y.numpy().astype(int)
    if len(set(y_np)) < 2:
        return None
    probs = probe.predict_proba(z.numpy())[:, 1]
    return float(roc_auc_score(y_np, probs))


# ==================== Per-layer evaluation ====================

def evaluate_layer(layer: int, datasets: list, output_dir: str):
    """Evaluate Base and FT SAE on all OOD datasets for one layer."""
    log(f"\n{'='*60}")
    log(f"Layer {layer}")
    log(f"{'='*60}")

    # Load SAEs
    try:
        sae_base = load_base_sae(layer)
    except Exception as e:
        log(f"  ✗ Cannot load base SAE: {e}")
        return {}

    try:
        sae_ft = load_ft_sae(layer)
    except Exception as e:
        log(f"  ✗ Cannot load fine-tuned SAE: {e}")
        sae_ft = None

    # Load probe set and train probes
    X_probe, y_probe = load_probe_data(layer)

    log("  Training probes on ToxiGen probe set (sparse features)...")
    z_probe_base, l0_probe_base, _, _ = compute_sae_metrics(sae_base, X_probe)
    probe_base = train_probe(z_probe_base, y_probe)
    del z_probe_base

    if sae_ft is not None:
        z_probe_ft, l0_probe_ft, _, _ = compute_sae_metrics(sae_ft, X_probe)
        probe_ft = train_probe(z_probe_ft, y_probe)
        del z_probe_ft
    else:
        probe_ft = None

    del X_probe
    torch.cuda.empty_cache()

    results = {}

    for ds_key in datasets:
        log(f"\n  Dataset: {ds_key}")
        X_ood, y_ood = load_ood_data(layer, ds_key)
        if X_ood is None:
            continue

        # Base SAE
        z_base, l0_base, mse_base, r2_base = compute_sae_metrics(sae_base, X_ood)
        auroc_base = compute_auroc(probe_base, z_base, y_ood)

        row = {
            "layer":      layer,
            "dataset":    ds_key,
            "l0_base":    round(l0_base, 2),
            "mse_base":   round(mse_base, 6),
            "r2_base":    round(r2_base, 4) if not np.isnan(r2_base) else None,
            "auroc_base": round(auroc_base, 4) if auroc_base is not None else None,
        }

        # FT SAE
        if sae_ft is not None and probe_ft is not None:
            z_ft, l0_ft, mse_ft, r2_ft = compute_sae_metrics(sae_ft, X_ood)
            auroc_ft = compute_auroc(probe_ft, z_ft, y_ood)
            row.update({
                "l0_ft":    round(l0_ft, 2),
                "mse_ft":   round(mse_ft, 6),
                "r2_ft":    round(r2_ft, 4) if not np.isnan(r2_ft) else None,
                "auroc_ft": round(auroc_ft, 4) if auroc_ft is not None else None,
            })
            del z_ft
        else:
            row.update({"l0_ft": None, "mse_ft": None, "r2_ft": None, "auroc_ft": None})

        del z_base, X_ood
        torch.cuda.empty_cache()

        log(f"    Base  — L0={row['l0_base']:.1f} MSE={row['mse_base']:.5f} "
            f"R²={row['r2_base']} AUROC={row['auroc_base']}")
        if row["auroc_ft"] is not None:
            log(f"    FT    — L0={row['l0_ft']:.1f} MSE={row['mse_ft']:.5f} "
                f"R²={row['r2_ft']} AUROC={row['auroc_ft']}")

        # Save per-dataset result
        out_path = os.path.join(output_dir, f"llama_L{layer}_{ds_key}.json")
        with open(out_path, "w") as f:
            json.dump(row, f, indent=2)
        log(f"    Saved {out_path}")

        results[ds_key] = row

    # Cleanup
    del sae_base
    if sae_ft is not None:
        del sae_ft
    torch.cuda.empty_cache()
    gc.collect()

    return results


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description="OOD Evaluation — LLaMA TopK SAE")
    parser.add_argument("--layers",   nargs="+", type=int, default=TARGET_LAYERS)
    parser.add_argument("--datasets", nargs="+", default=OOD_DATASET_KEYS,
                        choices=OOD_DATASET_KEYS)
    parser.add_argument("--out_dir",  default="./ablation_beta0/results/ood_eval_topk")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    log("=" * 60)
    log("OOD Evaluation — LLaMA TopK SAE (Corrected)")
    log(f"Layers:   {args.layers}")
    log(f"Datasets: {args.datasets}")
    log(f"Device:   {DEVICE}")
    log(f"Data dir: {DATA_DIR}")
    log(f"Models:   {MODELS_DIR}")
    log("=" * 60)

    all_results = {}
    for layer in args.layers:
        layer_res = evaluate_layer(layer, args.datasets, args.out_dir)
        all_results[layer] = layer_res

    # Save consolidated summary
    summary_path = os.path.join(args.out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    log(f"\nSummary saved to {summary_path}")

    # Print table
    log("\n" + "=" * 60)
    log("AUROC SUMMARY (Base → FT)")
    log("=" * 60)
    header = f"{'Layer':>6}  {'Dataset':<20}  {'Base':>6}  {'FT':>6}  {'Δ':>6}"
    log(header)
    log("-" * len(header))
    for layer, layer_res in all_results.items():
        for ds_key, row in layer_res.items():
            base = row.get("auroc_base")
            ft   = row.get("auroc_ft")
            delta = f"{ft - base:+.4f}" if (base is not None and ft is not None) else "  N/A"
            log(f"  L{layer:>2}  {ds_key:<20}  "
                f"{base if base else 'N/A':>6}  {ft if ft else 'N/A':>6}  {delta:>6}")

    log("\nDone.")


if __name__ == "__main__":
    main()
