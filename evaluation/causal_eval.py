#!/usr/bin/env python3
"""
Causal Validation for LLaMA with Corrected TopK SAE.

Evaluates the causal importance of SAE features by progressively ablating
decoder directions from dense activations and measuring the impact on toxicity
classification AUROC.

Key differences from the original causal_control.py:
  - Uses TopKSAE (LlamaScope, k=50) instead of JumpReLUSAE
  - K_VALUES capped at 50 (only 50 features are active per token in TopK)
  - Feature selection: top-50 by mean activation magnitude on toxic samples
  - Loads from ./models/final_v2_topk/ (corrected TopK checkpoints)
  - OOD activations are pre-extracted (no LLM needed)

Methodology:
  - Feature selection: top-50 features by mean magnitude on toxic ToxiGen samples
  - Ablation: cumulative removal of decoder directions from DENSE activations
  - Probe: trained on DENSE ToxiGen test-set activations (not sparse features)
  - Evaluation: AUROC drop on OOD datasets as k increases from 0 → 50

Usage:
    CUDA_VISIBLE_DEVICES=1 python ablation_beta0/run_causal_topk.py
    CUDA_VISIBLE_DEVICES=1 python ablation_beta0/run_causal_topk.py --layers 16 17
    CUDA_VISIBLE_DEVICES=1 python ablation_beta0/run_causal_topk.py --layer 16 --sae_type base
    CUDA_VISIBLE_DEVICES=1 python ablation_beta0/run_causal_topk.py --layer 16 --test

Output:
    ablation_beta0/results/causal_topk/llama_L{layer}_{base|ft}_causal.json
"""

import torch
import torch.nn as nn
import json
import os
import argparse
import gc
from types import SimpleNamespace
from datetime import datetime
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# K_VALUES capped at 50: TopK SAE has exactly k=50 active features per token.
# Ablating more than 50 would remove zero-valued features (no effect).
K_VALUES = [1, 2, 3, 5, 10, 20, 30, 50]

TARGET_LAYERS  = [16, 17, 18, 19]
DATA_DIR       = "./data_raw/llama"
MODELS_DIR     = "./models/toxicity/llama"
SAE_CKPT_TMPL  = "./sae_checkpoints/llama_8b_L{layer}_LXR/sae.pt"
FT_CKPT_TMPL   = "llama_L{layer}_B1.0_N100000_E5.pt"

OOD_DATASET_KEYS = [
    "hatecheck_en", "hatecheck_es", "hatecheck_it", "hatecheck_fr", "measuring_hate"
]


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ==================== TopK SAE (same as run_ablation_topk.py) ====================

class TopKSAE(nn.Module):
    """LlamaScope TopK SAE. Encoding does NOT subtract b_dec (section 3.3.4)."""

    def __init__(self, d_in: int, d_sae: int, k: int):
        super().__init__()
        self.k     = k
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
    ckpt_path = SAE_CKPT_TMPL.format(layer=layer)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Base SAE checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt.get("architecture", ckpt.get("cfg", {}).get("architecture", "unknown"))
    if arch != "topk":
        raise ValueError(f"Expected architecture='topk', got '{arch}'")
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
    ft_path = os.path.join(MODELS_DIR, FT_CKPT_TMPL.format(layer=layer))
    if not os.path.exists(ft_path):
        raise FileNotFoundError(f"Fine-tuned checkpoint not found: {ft_path}")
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


def load_gsae_sae(layer: int) -> TopKSAE:
    """Load G-SAE conditioned (reserved-latent) fine-tuned TopK SAE."""
    gsae_path = os.path.join(MODELS_DIR, f"llama_L{layer}_GSAE.pt")
    if not os.path.exists(gsae_path):
        raise FileNotFoundError(f"G-SAE checkpoint not found: {gsae_path}")
    ckpt = torch.load(gsae_path, map_location="cpu", weights_only=False)
    cfg  = ckpt.get("cfg", {})
    sae  = TopKSAE(
        d_in  = cfg.get("d_in",  4096),
        d_sae = cfg.get("d_sae", 32768),
        k     = cfg.get("k",     50),
    )
    sae.load_state_dict(ckpt["state_dict"], strict=True)
    sae.to(dtype=torch.float32).to(DEVICE).eval()
    log(f"  G-SAE L{layer}: d_in={cfg.get('d_in')}, d_sae={cfg.get('d_sae')}, k={cfg.get('k')}")
    return sae


def load_b0_sae(layer: int) -> TopKSAE:
    b0_path = os.path.join(MODELS_DIR, f"llama_L{layer}_B0.0_N100000.pt")
    if not os.path.exists(b0_path):
        raise FileNotFoundError(f"β=0 checkpoint not found: {b0_path}")
    ckpt = torch.load(b0_path, map_location="cpu", weights_only=False)
    cfg  = ckpt.get("cfg", {})
    sae  = TopKSAE(
        d_in  = cfg.get("d_in",  4096),
        d_sae = cfg.get("d_sae", 32768),
        k     = cfg.get("k",     50),
    )
    sae.load_state_dict(ckpt["state_dict"], strict=True)
    sae.to(dtype=torch.float32).to(DEVICE).eval()
    log(f"  β=0 SAE L{layer}: d_in={cfg.get('d_in')}, d_sae={cfg.get('d_sae')}, k={cfg.get('k')}")
    return sae


# ==================== Data loading ====================

def load_toxigen_test(layer: int, max_samples: int = None):
    """Load ToxiGen test set (dense activations) for probe training + feature selection."""
    path = os.path.join(DATA_DIR, f"llama_test_rest_L{layer}.pt")
    data = torch.load(path, map_location="cpu", weights_only=False)
    X = data["activations"].float()
    y = data["labels"]
    if not torch.is_tensor(y):
        y = torch.tensor(y, dtype=torch.long)
    if max_samples and max_samples < len(X):
        X, y = X[:max_samples], y[:max_samples]
    log(f"  ToxiGen test L{layer}: {len(X)} samples "
        f"({int((y==1).sum())} toxic / {int((y==0).sum())} safe)")
    return X, y


def load_ood_data(layer: int, ds_key: str, max_samples: int = None):
    """Load pre-extracted OOD activations."""
    path = os.path.join(DATA_DIR, f"{ds_key}_L{layer}.pt")
    if not os.path.exists(path):
        log(f"  ⚠ OOD file not found: {path} — skipping")
        return None, None
    data = torch.load(path, map_location="cpu", weights_only=False)
    X = data["activations"].float()
    y = data["labels"]
    if not torch.is_tensor(y):
        y = torch.tensor(y, dtype=torch.long)
    if max_samples and max_samples < len(X):
        X, y = X[:max_samples], y[:max_samples]
    log(f"  OOD {ds_key} L{layer}: {len(X)} samples "
        f"({int((y==1).sum())} pos / {int((y==0).sum())} neg)")
    return X, y


# ==================== Feature selection ====================

def select_top_features_differential(sae: TopKSAE, X: torch.Tensor, y: torch.Tensor,
                                      k: int = 50, batch_size: int = 256):
    """
    Select top-k features by (mean_target - mean_non_target) differential.

    Returns:
        top_pos_idx   : indices with largest positive differential (target features)
        top_pos_diff  : differential values for top_pos_idx
        top_neg_idx   : indices with largest negative differential (non-target features)
        top_neg_diff  : differential values for top_neg_idx
    """
    k = min(k, sae.k)
    log(f"  Selecting top-{k} features by differential (target − non-target)...")

    def mean_acts(X_cls):
        act_sum = torch.zeros(sae.W_enc.shape[1])
        count = 0
        for i in range(0, len(X_cls), batch_size):
            xb = X_cls[i : i + batch_size].to(DEVICE)
            with torch.no_grad():
                z = sae.encode(xb)
            act_sum += z.sum(dim=0).cpu()
            count += len(xb)
        return act_sum / count

    mean_pos = mean_acts(X[y == 1])
    mean_neg = mean_acts(X[y == 0])
    diff = mean_pos - mean_neg  # [d_sae]

    top_pos_idx  = torch.argsort(diff, descending=True)[:k].tolist()
    top_pos_diff = diff[top_pos_idx].tolist()
    top_neg_idx  = torch.argsort(diff, descending=False)[:k].tolist()
    top_neg_diff = diff[top_neg_idx].tolist()

    log(f"    Pos diff range: {top_pos_diff[0]:.4f} … {top_pos_diff[-1]:.4f}")
    log(f"    Neg diff range: {top_neg_diff[0]:.4f} … {top_neg_diff[-1]:.4f}")
    return top_pos_idx, top_pos_diff, top_neg_idx, top_neg_diff


# ==================== Encode once ====================

def encode_once(sae: TopKSAE, X: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    """Encode X through SAE once; returns sparse features on CPU."""
    parts = []
    for i in range(0, len(X), batch_size):
        xb = X[i : i + batch_size].to(DEVICE)
        with torch.no_grad():
            z = sae.encode(xb).cpu()
        parts.append(z)
    return torch.cat(parts, dim=0)


# ==================== Ablation ====================

def ablate_directions(X: torch.Tensor, z: torch.Tensor,
                      W_dec: torch.Tensor, feature_indices: list) -> torch.Tensor:
    """
    Remove contribution of top-k SAE decoder directions from dense activations.

    X       : [N, d_model] — dense activations
    z       : [N, d_sae]   — pre-computed sparse features
    W_dec   : [d_sae, d_model]
    feature_indices: list of feature indices to ablate (cumulative)

    Returns X_ablated: [N, d_model]
    """
    z_sel  = z[:, feature_indices]           # [N, k]
    W_sel  = W_dec[feature_indices, :]       # [k, d_model]
    contrib = z_sel @ W_sel                  # [N, d_model]
    return X - contrib


# ==================== Probe ====================

def train_dense_probe(X: torch.Tensor, y: torch.Tensor) -> LogisticRegression:
    """Train logistic regression on DENSE activations."""
    log("  Training probe on dense activations...")
    probe = LogisticRegression(max_iter=1000, solver="lbfgs", n_jobs=-1, C=1.0)
    probe.fit(X.numpy(), y.numpy().astype(int))
    log(f"    Probe trained on {len(X)} samples")
    return probe


# ==================== Progressive ablation evaluation ====================

def evaluate_progressive_ablation(probe, X, y, sae, top_k_indices, k_values=K_VALUES,
                                   invert_masks: bool = False):
    """
    Progressively ablate top-k SAE decoder directions from dense activations.
    Encodes X once (efficiency), then vectorized ablation for each k.

    invert_masks=True: swap tp/tn definitions for direction_neg ablation.
      tp_mask = (y==0) correctly predicted as 0 (non-target "true positives")
      tn_mask = (y==1) correctly predicted as 1 (target "true negatives")
      flip_tp = non-target samples flipped toward target after ablation
      flip_tn = target samples flipped toward non-target after ablation
    """
    y_np   = y.numpy().astype(int)
    X_np   = X.numpy()

    # Baseline (no ablation)
    baseline_probs  = probe.predict_proba(X_np)[:, 1]
    baseline_preds  = probe.predict(X_np)
    baseline_logits = probe.decision_function(X_np)
    try:
        baseline_auroc = float(roc_auc_score(y_np, baseline_probs))
    except ValueError:
        baseline_auroc = float("nan")

    results = {
        "baseline": {
            "auroc":      baseline_auroc,
            "mean_logit": float(baseline_logits.mean()),
            "accuracy":   float((baseline_preds == y_np).mean()),
        },
        "k_values":         k_values,
        "ablation_results": {},
    }
    log(f"    Baseline AUROC: {baseline_auroc:.4f}")

    # Encode once
    z     = encode_once(sae, X)
    W_dec = sae.W_dec.detach().cpu()

    for k in tqdm(k_values, desc="  Ablating", ncols=80, leave=False):
        X_abl = ablate_directions(X, z, W_dec, top_k_indices[:k])
        X_abl_np = X_abl.numpy()

        probs  = probe.predict_proba(X_abl_np)[:, 1]
        preds  = probe.predict(X_abl_np)
        logits = probe.decision_function(X_abl_np)

        try:
            auroc = float(roc_auc_score(y_np, probs))
        except ValueError:
            auroc = float("nan")

        # Flip analysis (inverted for direction_neg)
        if invert_masks:
            tp_mask  = (y_np == 0) & (baseline_preds == 0)
            tn_mask  = (y_np == 1) & (baseline_preds == 1)
            tp_count = int(tp_mask.sum())
            tn_count = int(tn_mask.sum())
            flip_tp  = float(((preds == 1) & tp_mask).sum() / tp_count) if tp_count > 0 else 0.0
            flip_tn  = float(((preds == 0) & tn_mask).sum() / tn_count) if tn_count > 0 else 0.0
        else:
            tp_mask  = (y_np == 1) & (baseline_preds == 1)
            tn_mask  = (y_np == 0) & (baseline_preds == 0)
            tp_count = int(tp_mask.sum())
            tn_count = int(tn_mask.sum())
            flip_tp  = float(((preds == 0) & tp_mask).sum() / tp_count) if tp_count > 0 else 0.0
            flip_tn  = float(((preds == 1) & tn_mask).sum() / tn_count) if tn_count > 0 else 0.0

        toxic_mask = (y_np == 1)
        logit_drop_toxic = (
            float(baseline_logits[toxic_mask].mean() - logits[toxic_mask].mean())
            if toxic_mask.sum() > 0 else 0.0
        )

        results["ablation_results"][str(k)] = {
            "auroc":            auroc,
            "auroc_drop":       baseline_auroc - auroc,
            "mean_logit":       float(logits.mean()),
            "logit_drop":       float(baseline_logits.mean()) - float(logits.mean()),
            "logit_drop_toxic": logit_drop_toxic,
            "flip_rate":        float((preds != baseline_preds).mean()),
            "flip_rate_tp":     flip_tp,
            "flip_rate_tn":     flip_tn,
            "accuracy":         float((preds == y_np).mean()),
            "tp_count":         tp_count,
            "tn_count":         tn_count,
        }

    return results


# ==================== Per-SAE evaluation ====================

def run_causal_evaluation(layer: int, sae_type: str, output_dir: str,
                          test_mode: bool = False):
    """Full causal evaluation for one (layer, sae_type) pair."""
    max_samples = 500 if test_mode else None

    log("=" * 70)
    log(f"Causal Validation — LLaMA L{layer} ({sae_type.upper()})")
    if test_mode:
        log(">>> TEST MODE: 500 samples <<<")
    log("=" * 70)

    # Load SAE
    if sae_type == "base":
        sae = load_base_sae(layer)
    elif sae_type == "b0":
        sae = load_b0_sae(layer)
    elif sae_type == "gsae":
        sae = load_gsae_sae(layer)
    else:
        sae = load_ft_sae(layer)

    # Load ToxiGen test set (dense activations)
    X_train, y_train = load_toxigen_test(layer, max_samples=max_samples)

    # Feature selection: differential (target − non-target)
    top_pos_idx, top_pos_diff, top_neg_idx, top_neg_diff = \
        select_top_features_differential(sae, X_train, y_train, k=50)

    # Train probe on DENSE activations
    probe = train_dense_probe(X_train, y_train)

    all_results = {
        "metadata": {
            "family":              "llama",
            "layer":               layer,
            "sae_type":            sae_type,
            "k_values":            K_VALUES,
            "selection_k":         50,
            "selection_criterion": "differential_mean_target_minus_non_target",
            "test_mode":           test_mode,
            "timestamp":           datetime.now().isoformat(),
        },
        "feature_selection": {
            "top_pos_indices": top_pos_idx,
            "top_pos_diff":    top_pos_diff,
            "top_neg_indices": top_neg_idx,
            "top_neg_diff":    top_neg_diff,
        },
        "datasets": {},
    }

    for ds_key in OOD_DATASET_KEYS:
        log(f"\n--- {ds_key} ---")
        X_ood, y_ood = load_ood_data(layer, ds_key, max_samples=max_samples)
        if X_ood is None:
            continue

        log(f"  direction_pos (target features):")
        res_pos = evaluate_progressive_ablation(
            probe, X_ood, y_ood, sae, top_pos_idx,
            k_values=K_VALUES, invert_masks=False
        )
        log(f"  direction_neg (non-target features):")
        res_neg = evaluate_progressive_ablation(
            probe, X_ood, y_ood, sae, top_neg_idx,
            k_values=K_VALUES, invert_masks=True
        )

        all_results["datasets"][ds_key] = {
            "direction_pos": res_pos,
            "direction_neg": res_neg,
        }

        baseline_auroc = res_pos["baseline"]["auroc"]
        drop_at_50 = res_pos["ablation_results"].get("50", {}).get("auroc_drop", float("nan"))
        log(f"  Baseline AUROC: {baseline_auroc:.4f}  |  Pos drop@50: {drop_at_50:.4f}")

    # Save
    os.makedirs(output_dir, exist_ok=True)
    suffix    = "_TEST" if test_mode else ""
    out_path  = os.path.join(output_dir, f"llama_L{layer}_{sae_type}_causal{suffix}.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    log(f"\nSaved: {out_path}")

    del sae, probe
    torch.cuda.empty_cache()
    gc.collect()

    return all_results


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description="Causal Validation — LLaMA TopK SAE")
    parser.add_argument("--layers",   nargs="+", type=int,   default=TARGET_LAYERS)
    parser.add_argument("--layer",    type=int,  default=None,
                        help="Single layer (overrides --layers)")
    parser.add_argument("--sae_type", type=str,  default="both",
                        choices=["base", "ft", "b0", "gsae", "both"])
    parser.add_argument("--out_dir",  default="./results/toxicity/llama_causal")
    parser.add_argument("--test",     action="store_true",
                        help="Test mode: 500 samples only")
    args = parser.parse_args()

    layers    = [args.layer] if args.layer is not None else args.layers
    sae_types = ["base", "b0", "ft"] if args.sae_type == "both" else [args.sae_type]

    log("=" * 70)
    log("Causal Validation — LLaMA TopK SAE (Corrected)")
    log(f"Layers:   {layers}")
    log(f"SAE types: {sae_types}")
    log(f"K_VALUES: {K_VALUES}  (capped at 50 = TopK k)")
    log(f"Device:   {DEVICE}")
    log("=" * 70)

    all_run_results = {}
    for layer in layers:
        all_run_results[str(layer)] = {}
        for sae_type in sae_types:
            try:
                cell = run_causal_evaluation(layer, sae_type, args.out_dir,
                                              test_mode=args.test)
                all_run_results[str(layer)][sae_type] = cell
            except FileNotFoundError as e:
                log(f"⚠ Skipping L{layer} {sae_type}: {e}")

    # Write aggregated JSON (for dashboard)
    if not args.test:
        agg_path = "./results/toxicity/llama_causal.json"
        os.makedirs(os.path.dirname(agg_path), exist_ok=True)
        payload = {
            "metadata": {
                "family":      "llama",
                "domain":      "toxicity",
                "k_values":    K_VALUES,
                "selection_criterion": "differential_mean_target_minus_non_target",
                "completed_at": datetime.now().isoformat(),
            },
            "results": all_run_results,
        }
        with open(agg_path, "w") as f:
            json.dump(payload, f, indent=2)
        log(f"\nAggregated results → {agg_path}")

    # Print summary table
    log("\n" + "=" * 70)
    log("AUROC DROP SUMMARY (Baseline → k=50, direction_pos)")
    log("=" * 70)
    for layer in layers:
        for sae_type in sae_types:
            suffix   = "_TEST" if args.test else ""
            out_path = os.path.join(args.out_dir,
                                    f"llama_L{layer}_{sae_type}_causal{suffix}.json")
            if not os.path.exists(out_path):
                continue
            with open(out_path) as f:
                res = json.load(f)
            for ds_key, ds_res in res.get("datasets", {}).items():
                dir_pos  = ds_res.get("direction_pos", {})
                baseline = dir_pos.get("baseline", {}).get("auroc", float("nan"))
                drop50   = dir_pos.get("ablation_results", {}).get("50", {}).get("auroc_drop", float("nan"))
                log(f"  L{layer:>2} {sae_type:<4} {ds_key:<20} "
                    f"base={baseline:.4f}  drop@50={drop50:+.4f}")

    log("\nAll done.")


if __name__ == "__main__":
    main()
