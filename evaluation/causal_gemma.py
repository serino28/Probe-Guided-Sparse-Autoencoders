#!/usr/bin/env python3
"""
Causal Validation for Gemma with GemmaScope JumpReLU SAE.

Evaluates the causal importance of SAE features by progressively ablating
decoder directions from dense activations and measuring the impact on toxicity
classification AUROC.

Three conditions:
  - base : GemmaScope base SAE (sae_lens JumpReLU, loaded from ./sae_checkpoints/)
  - b0   : β=0 fine-tune (MSE-only), loaded from ./models/toxicity/gemma/
  - ft   : ProbeSAE (MSE+BCE), loaded from ./models/toxicity/gemma/

Layers: [13, 16, 24, 25]

Methodology:
  - Feature selection: top-50 features by mean activation magnitude on toxic ToxiGen samples
  - Ablation: cumulative removal of decoder directions from DENSE activations
  - Probe: trained on DENSE ToxiGen test-set activations (not sparse features)
  - Evaluation: AUROC drop on OOD datasets as k increases from 0 → 50

Usage:
    python -m evaluation.causal_gemma
    python -m evaluation.causal_gemma --layers 13 16 24 25
    python -m evaluation.causal_gemma --layers 13 --sae_types base b0 ft
    python -m evaluation.causal_gemma --gpu_id 1 --test

Output:
    results/toxicity/gemma_causal/gemma_L{layer}_{base|b0|ft}_causal.json
"""

import torch
import json
import os
import argparse
import gc
from datetime import datetime
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

# ==================== Constants ====================

K_VALUES = [1, 2, 3, 5, 10, 20, 30, 50]

TARGET_LAYERS = [13, 16, 24, 25]

DATA_DIR    = "./data_raw/gemma"
MODELS_DIR  = "./models/toxicity/gemma"
BASE_CKPT_TMPL = "./sae_checkpoints/gemma_2b_L{layer}/sae.pt"

# β=0 checkpoints: same beta suffix for all layers
B0_CKPT_TMPL = "gemma_L{layer}_B0.0_N100000_E5.pt"

# ProbeSAE (ft) checkpoint: all layers use B1.0 for toxicity
FT_BETA = {13: "B1.0", 16: "B1.0", 24: "B1.0", 25: "B1.0"}
FT_CKPT_TMPL = "gemma_L{layer}_{beta}_N100000.pt"

OOD_DATASET_KEYS = [
    "hatecheck_en", "hatecheck_es", "hatecheck_it", "hatecheck_fr", "measuring_hate"
]


# ==================== Logging ====================

def ts():
    return datetime.now().strftime("%H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


# ==================== SAE loading ====================

def load_base_sae(layer: int):
    """Load GemmaScope base JumpReLU SAE from local checkpoint."""
    from probesae.models.load_sae import load_sae
    ckpt_path = BASE_CKPT_TMPL.format(layer=layer)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Base SAE checkpoint not found: {ckpt_path}")
    sae = load_sae("gemma", layer, ckpt_path)
    log(f"  Base SAE L{layer}: d_sae={sae.cfg.d_sae}")
    return sae


def _load_jumprelu_from_finetuned(ckpt_path: str, label: str):
    """
    Load a JumpReLU SAE from a fine-tuned checkpoint.

    Fine-tuned checkpoint format:
        {
          "model_state": {"sae.W_enc": ..., "sae.b_enc": ..., ...},
          "sae_cfg":     {dict of SAEConfig fields},
          "args":        ...,
          "metrics":     ...,
        }
    """
    from sae_lens.saes.jumprelu_sae import JumpReLUSAE
    from sae_lens import SAEConfig

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"{label} checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Extract SAE sub-keys from model_state (strip "sae." prefix)
    sae_state = {
        k.replace("sae.", ""): v
        for k, v in ckpt["model_state"].items()
        if k.startswith("sae.")
    }

    sae_cfg_dict = dict(ckpt["sae_cfg"])
    sae_cfg_dict["architecture"] = "jumprelu"
    sae_cfg = SAEConfig.from_dict(sae_cfg_dict)

    sae = JumpReLUSAE(sae_cfg)
    sae.load_state_dict(sae_state, strict=False)
    sae.to(dtype=torch.float32)
    sae.eval()
    return sae


def load_b0_sae(layer: int):
    """Load β=0 (MSE-only) fine-tuned JumpReLU SAE."""
    ckpt_path = os.path.join(MODELS_DIR, B0_CKPT_TMPL.format(layer=layer))
    sae = _load_jumprelu_from_finetuned(ckpt_path, f"β=0 L{layer}")
    log(f"  β=0 SAE L{layer}: d_sae={sae.cfg.d_sae}")
    return sae


def load_ft_sae(layer: int):
    """Load ProbeSAE (MSE+BCE) fine-tuned JumpReLU SAE."""
    beta = FT_BETA[layer]
    ckpt_path = os.path.join(MODELS_DIR, FT_CKPT_TMPL.format(layer=layer, beta=beta))
    sae = _load_jumprelu_from_finetuned(ckpt_path, f"ft L{layer}")
    log(f"  FT SAE L{layer} ({beta}): d_sae={sae.cfg.d_sae}")
    return sae


def load_gsae_sae(layer: int):
    """Load G-SAE conditioned (reserved-latent) fine-tuned JumpReLU SAE."""
    ckpt_path = os.path.join(MODELS_DIR, f"gemma_L{layer}_GSAE.pt")
    sae = _load_jumprelu_from_finetuned(ckpt_path, f"gsae L{layer}")
    log(f"  G-SAE L{layer}: d_sae={sae.cfg.d_sae}")
    return sae


# ==================== Data loading ====================

def load_toxigen_test(layer: int, max_samples: int = None):
    """Load ToxiGen test set (dense activations) for probe training + feature selection."""
    path = os.path.join(DATA_DIR, f"gemma_test_rest_L{layer}.pt")
    data = torch.load(path, map_location="cpu", weights_only=False)
    X = data["activations"].float()
    y = data["labels"]
    if not torch.is_tensor(y):
        y = torch.tensor(y, dtype=torch.long)
    else:
        y = y.long()
    if max_samples and max_samples < len(X):
        X, y = X[:max_samples], y[:max_samples]
    log(f"  ToxiGen test L{layer}: {len(X)} samples "
        f"({int((y == 1).sum())} toxic / {int((y == 0).sum())} safe)")
    return X, y


def load_ood_data(layer: int, ds_key: str, max_samples: int = None):
    """Load pre-extracted OOD activations."""
    path = os.path.join(DATA_DIR, f"{ds_key}_L{layer}.pt")
    if not os.path.exists(path):
        log(f"  WARNING: OOD file not found: {path} — skipping")
        return None, None
    data = torch.load(path, map_location="cpu", weights_only=False)
    X = data["activations"].float()
    y = data["labels"]
    if not torch.is_tensor(y):
        y = torch.tensor(y, dtype=torch.long)
    else:
        y = y.long()
    if max_samples and max_samples < len(X):
        X, y = X[:max_samples], y[:max_samples]
    log(f"  OOD {ds_key} L{layer}: {len(X)} samples "
        f"({int((y == 1).sum())} pos / {int((y == 0).sum())} neg)")
    return X, y


# ==================== Feature selection ====================

def select_top_features_differential(sae, X: torch.Tensor, y: torch.Tensor,
                                      k: int = 50, batch_size: int = 256,
                                      device: str = "cpu"):
    """
    Select top-k features by (mean_target - mean_non_target) differential.

    Returns:
        top_pos_idx   : indices with largest positive differential (target features)
        top_pos_diff  : differential values for top_pos_idx
        top_neg_idx   : indices with largest negative differential (non-target features)
        top_neg_diff  : differential values for top_neg_idx
    """
    log(f"  Selecting top-{k} features by differential (target − non-target)...")
    d_sae = sae.cfg.d_sae

    def mean_acts(X_cls):
        act_sum = torch.zeros(d_sae)
        count = 0
        for i in range(0, len(X_cls), batch_size):
            xb = X_cls[i: i + batch_size].to(device)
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

    log(f"    Pos diff range: {top_pos_diff[0]:.4f} ... {top_pos_diff[-1]:.4f}")
    log(f"    Neg diff range: {top_neg_diff[0]:.4f} ... {top_neg_diff[-1]:.4f}")
    return top_pos_idx, top_pos_diff, top_neg_idx, top_neg_diff


# ==================== Encode once ====================

def encode_once(sae, X: torch.Tensor, batch_size: int = 256,
                device: str = "cpu") -> torch.Tensor:
    """Encode X through SAE once; returns sparse features on CPU."""
    parts = []
    for i in range(0, len(X), batch_size):
        xb = X[i: i + batch_size].to(device)
        with torch.no_grad():
            z = sae.encode(xb).cpu()
        parts.append(z)
    return torch.cat(parts, dim=0)


# ==================== Ablation ====================

def ablate_directions(X: torch.Tensor, z: torch.Tensor,
                      W_dec: torch.Tensor, feature_indices: list) -> torch.Tensor:
    """
    Remove contribution of top-k SAE decoder directions from dense activations.

    X              : [N, d_model] — dense activations
    z              : [N, d_sae]   — pre-computed sparse features
    W_dec          : [d_sae, d_model]
    feature_indices: list of feature indices to ablate (cumulative)

    Returns X_ablated: [N, d_model]
    """
    z_sel   = z[:, feature_indices]      # [N, k]
    W_sel   = W_dec[feature_indices, :]  # [k, d_model]
    contrib = z_sel @ W_sel              # [N, d_model]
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

def evaluate_progressive_ablation(probe, X, y, sae, top_k_indices,
                                   k_values=K_VALUES, device: str = "cpu",
                                   invert_masks: bool = False):
    """
    Progressively ablate top-k SAE decoder directions from dense activations.
    Encodes X once (efficiency), then vectorized ablation for each k.

    invert_masks=True: swap tp/tn definitions for direction_neg ablation.
      tp_mask = (y==0) correctly predicted as 0 (non-target "true positives")
      flip_tp = non-target samples flipped toward target after ablation
    """
    y_np = y.numpy().astype(int)
    X_np = X.numpy()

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
    z     = encode_once(sae, X, device=device)
    W_dec = sae.W_dec.detach().cpu()  # [d_sae, d_in]

    for k in tqdm(k_values, desc="  Ablating", ncols=80, leave=False):
        X_abl    = ablate_directions(X, z, W_dec, top_k_indices[:k])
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

def run_causal_eval(layer: int, sae_type: str, output_dir: str,
                    test_mode: bool = False, device: str = "cpu"):
    """Full causal evaluation for one (layer, sae_type) pair."""
    max_samples = 500 if test_mode else None

    log("=" * 70)
    log(f"Causal Validation — Gemma L{layer} ({sae_type.upper()})")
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

    sae.to(device)

    # Load ToxiGen test set (dense activations)
    X_train, y_train = load_toxigen_test(layer, max_samples=max_samples)

    # Feature selection: differential (target − non-target)
    top_pos_idx, top_pos_diff, top_neg_idx, top_neg_diff = \
        select_top_features_differential(sae, X_train, y_train, k=50, device=device)

    # Train probe on DENSE activations
    probe = train_dense_probe(X_train, y_train)

    all_results = {
        "metadata": {
            "family":              "gemma",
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
            k_values=K_VALUES, device=device, invert_masks=False
        )
        log(f"  direction_neg (non-target features):")
        res_neg = evaluate_progressive_ablation(
            probe, X_ood, y_ood, sae, top_neg_idx,
            k_values=K_VALUES, device=device, invert_masks=True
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
    suffix   = "_TEST" if test_mode else ""
    out_path = os.path.join(output_dir, f"gemma_L{layer}_{sae_type}_causal{suffix}.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    log(f"\nSaved: {out_path}")

    del sae, probe
    gc.collect()
    torch.cuda.empty_cache()

    return all_results


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description="Causal Validation — Gemma JumpReLU SAE")
    parser.add_argument("--layers",    nargs="+", type=int, default=TARGET_LAYERS,
                        help="Layers to evaluate (default: 13 16 24 25)")
    parser.add_argument("--sae_types", nargs="+", type=str, default=["base", "b0", "ft"],
                        choices=["base", "b0", "ft", "gsae"],
                        help="SAE conditions to evaluate (default: base b0 ft)")
    parser.add_argument("--gpu_id",    type=int, default=0,
                        help="CUDA device ID (default: 0)")
    parser.add_argument("--out_dir",   default="./results/toxicity/gemma_causal",
                        help="Output directory for JSON results")
    parser.add_argument("--test",      action="store_true",
                        help="Test mode: limit to 500 samples per dataset")
    args = parser.parse_args()

    # Device setup
    if torch.cuda.is_available():
        device = f"cuda:{args.gpu_id}"
    else:
        device = "cpu"

    log("=" * 70)
    log("Causal Validation — Gemma JumpReLU SAE")
    log(f"Layers:    {args.layers}")
    log(f"SAE types: {args.sae_types}")
    log(f"K_VALUES:  {K_VALUES}")
    log(f"Device:    {device}")
    log(f"Out dir:   {args.out_dir}")
    log("=" * 70)

    for layer in args.layers:
        for sae_type in args.sae_types:
            try:
                run_causal_eval(
                    layer, sae_type, args.out_dir,
                    test_mode=args.test, device=device
                )
            except FileNotFoundError as e:
                log(f"WARNING: Skipping L{layer} {sae_type}: {e}")
            except Exception as e:
                log(f"ERROR: L{layer} {sae_type} failed: {e}")
                raise

    # Summary table
    log("\n" + "=" * 70)
    log("AUROC DROP SUMMARY (Baseline -> k=50, direction_pos)")
    log("=" * 70)
    for layer in args.layers:
        for sae_type in args.sae_types:
            suffix   = "_TEST" if args.test else ""
            out_path = os.path.join(
                args.out_dir, f"gemma_L{layer}_{sae_type}_causal{suffix}.json"
            )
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
