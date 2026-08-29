"""
Step 4 Evaluation — Gemma Toxicity (ID + OOD), all 3 conditions.

Evaluates Base, β=0 and ProbeSAE SAEs on pre-extracted Gemma activations.
No Gemma model needed — all activations are already in data_raw/gemma/.

Conditions:
  base  — GemmaScope 16k canonical (sae_checkpoints/gemma_2b_L{layer}/sae.pt)
  b0    — MSE-only fine-tuned (models/toxicity/gemma/gemma_L{layer}_B0.0_N100000_E5.pt)
  ft    — ProbeSAE (models/toxicity/gemma/gemma_L{layer}_B1.0_N100000.pt)

Metrics per (layer × condition × dataset):
  AUROC   — probe trained on probe_8k sparse features, eval on test/OOD
  R²      — reconstruction quality on test/OOD dense activations
  L0      — mean active features per sample
  MSE     — mean squared reconstruction error

Output:
  results/toxicity/gemma_id.json       — all conditions, ID
  results/toxicity/gemma_ood.json      — all conditions, OOD
  results/toxicity/gemma_beta0_id.json — β=0 only slice (plan-compliant naming)
  results/toxicity/gemma_beta0_ood.json
  logs/step4_eval/STEP4_eval_<ts>.log

Usage:
  CUDA_VISIBLE_DEVICES=0 python -m evaluation.run_step4_eval [--gpu_id 0]
  CUDA_VISIBLE_DEVICES=0 python -m evaluation.run_step4_eval --layers 13 16
  CUDA_VISIBLE_DEVICES=0 python -m evaluation.run_step4_eval --conditions b0
"""
import argparse
import gc
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from probesae.models.load_sae import load_sae
from probesae.eval_utils import (
    compute_l0, compute_mse, compute_r2,
    eval_probe_auroc, get_reconstructions, get_z_sparse, train_probe,
)

LAYERS     = [13, 16, 24, 25]
CONDITIONS = ["base", "b0", "ft"]
DATA_DIR   = "./data_raw/gemma"
SAE_DIR    = "./sae_checkpoints"
MODELS_DIR = "./models/toxicity/gemma"
RESULTS    = "./results/toxicity"
LOG_DIR    = "./logs/step4_eval"

OOD_DATASETS = [
    "hatecheck_en", "hatecheck_es", "hatecheck_it",
    "hatecheck_fr", "measuring_hate",
]

# ProbeSAE (ft) uses β=1.0 for all 4 layers
FT_CKPT = {
    layer: os.path.join(MODELS_DIR, f"gemma_L{layer}_B1.0_N100000.pt")
    for layer in LAYERS
}
B0_CKPT = {
    layer: os.path.join(MODELS_DIR, f"gemma_L{layer}_B0.0_N100000_E5.pt")
    for layer in LAYERS
}


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._f = open(path, "w", buffering=1)
        self._s = sys.stdout

    def write(self, d):
        self._s.write(d); self._f.write(d)

    def flush(self):
        self._s.flush(); self._f.flush()

    def close(self):
        self._f.close()


def ts():    return datetime.now().strftime("%H:%M:%S")
def ts_long(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def ts_file(): return datetime.now().strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------------------
# SAE loading
# ---------------------------------------------------------------------------

def _load_finetuned_sae(ckpt_path: str, device: str):
    """
    Load a fine-tuned Gemma JumpReLU SAE from a TaskGuidedSAE checkpoint.
    Works for both β=0 and ProbeSAE (ft) — same checkpoint format.
    """
    from sae_lens.saes.jumprelu_sae import JumpReLUSAE
    from sae_lens import SAEConfig

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sae_cfg_dict = {**ckpt["sae_cfg"], "architecture": "jumprelu"}
    sae_state = {
        k.replace("sae.", ""): v
        for k, v in ckpt["model_state"].items()
        if k.startswith("sae.")
    }
    sae = JumpReLUSAE(SAEConfig.from_dict(sae_cfg_dict))
    sae.load_state_dict(sae_state, strict=False)
    sae.to(dtype=torch.float32).to(device)
    sae.eval()
    return sae


def load_condition_sae(layer: int, condition: str, device: str):
    if condition == "base":
        path = os.path.join(SAE_DIR, f"gemma_2b_L{layer}", "sae.pt")
        sae = load_sae("gemma", layer, path)
    elif condition == "b0":
        sae = _load_finetuned_sae(B0_CKPT[layer], device)
    else:  # ft / ProbeSAE
        sae = _load_finetuned_sae(FT_CKPT[layer], device)
    return sae.to(device)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_pt(name: str, layer: int):
    path = os.path.join(DATA_DIR, f"{name}_L{layer}.pt")
    d = torch.load(path, map_location="cpu", weights_only=False)
    X = d["activations"].float()
    y = d["labels"]
    if not torch.is_tensor(y):
        y = torch.tensor(y)
    return X, y.float()


def load_gemma_split(split_name: str, layer: int):
    return load_pt(f"gemma_{split_name}", layer)


# ---------------------------------------------------------------------------
# Per-(layer, condition) evaluation
# ---------------------------------------------------------------------------

def eval_one(sae, X_probe, Y_probe, X_eval, Y_eval, device: str) -> dict:
    """
    Compute AUROC, R², L0, MSE for one (layer, condition, dataset) cell.
    Probe trained on probe sparse features; evaluated on X_eval sparse features.
    """
    z_probe = get_z_sparse(sae, X_probe, device=device)
    z_eval  = get_z_sparse(sae, X_eval,  device=device)
    auroc   = eval_probe_auroc(z_probe, Y_probe, z_eval, Y_eval)

    x_recon = get_reconstructions(sae, X_eval, device=device)
    l0      = compute_l0(z_eval)
    r2      = compute_r2(X_eval, x_recon)
    mse     = compute_mse(X_eval, x_recon)

    return {
        "auroc":      auroc,
        "r2":         r2,
        "l0":         l0,
        "mse":        mse,
        "n_samples":  len(X_eval),
    }


# ---------------------------------------------------------------------------
# Main evaluation loops
# ---------------------------------------------------------------------------

def run_id_eval(layers: list, conditions: list, device: str) -> dict:
    print(f"\n[{ts()}] ===== ID Evaluation =====", flush=True)
    results = {}

    for layer in layers:
        results[str(layer)] = {}
        X_probe, Y_probe = load_gemma_split("probe_8k",  layer)
        X_test,  Y_test  = load_gemma_split("test_rest", layer)

        for cond in conditions:
            sae = load_condition_sae(layer, cond, device)
            r   = eval_one(sae, X_probe, Y_probe, X_test, Y_test, device)
            results[str(layer)][cond] = r

            print(
                f"  L{layer} {cond:4}: AUROC={r['auroc']:.4f}  "
                f"R²={r['r2']:.4f}  L0={r['l0']:.1f}  MSE={r['mse']:.6f}",
                flush=True,
            )
            sae.cpu()
            del sae
            torch.cuda.empty_cache()
            gc.collect()

    return results


def run_ood_eval(layers: list, conditions: list, device: str) -> dict:
    print(f"\n[{ts()}] ===== OOD Evaluation =====", flush=True)
    results = {}

    for layer in layers:
        results[str(layer)] = {}
        X_probe, Y_probe = load_gemma_split("probe_8k", layer)

        for cond in conditions:
            results[str(layer)][cond] = {}
            sae = load_condition_sae(layer, cond, device)

            for ds_key in OOD_DATASETS:
                path = os.path.join(DATA_DIR, f"{ds_key}_L{layer}.pt")
                if not os.path.exists(path):
                    print(f"  L{layer} {cond} {ds_key}: missing — skip", flush=True)
                    continue

                X_ood, Y_ood = load_pt(ds_key, layer)
                r = eval_one(sae, X_probe, Y_probe, X_ood, Y_ood, device)
                results[str(layer)][cond][ds_key] = r

                print(
                    f"  L{layer} {cond:4} {ds_key:<20}: "
                    f"AUROC={r['auroc']:.4f}  L0={r['l0']:.1f}",
                    flush=True,
                )

            sae.cpu()
            del sae
            torch.cuda.empty_cache()
            gc.collect()

    return results


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def save_json(payload: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[{ts()}] → {path}", flush=True)


def extract_b0_slice(results: dict) -> dict:
    """Extract only the b0 condition from a full results dict."""
    return {layer: {"b0": conds.get("b0")} for layer, conds in results.items()}


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def print_id_summary(id_results: dict):
    print(f"\n[{ts()}] --- ID summary ---", flush=True)
    print(f"{'Layer':>5}  {'Cond':>4}  {'AUROC':>7}  {'R²':>7}  {'L0':>6}  {'MSE':>10}", flush=True)
    for layer_key in sorted(id_results):
        for cond, r in id_results[layer_key].items():
            print(
                f"  L{layer_key:>2}   {cond:>4}  "
                f"{r['auroc']:>7.4f}  {r['r2']:>7.4f}  "
                f"{r['l0']:>6.1f}  {r['mse']:>10.6f}",
                flush=True,
            )


def print_ood_summary(ood_results: dict):
    print(f"\n[{ts()}] --- OOD mean AUROC per (layer, condition) ---", flush=True)
    for layer_key in sorted(ood_results):
        for cond, ds_dict in ood_results[layer_key].items():
            aurocs = [v["auroc"] for v in ds_dict.values() if v and "auroc" in v]
            if aurocs:
                print(
                    f"  L{layer_key:>2}  {cond:>4}: "
                    f"mean={sum(aurocs)/len(aurocs):.4f}  "
                    f"({', '.join(f'{a:.3f}' for a in aurocs)})",
                    flush=True,
                )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id",    type=int, default=0)
    parser.add_argument("--layers",    type=int, nargs="+", default=LAYERS)
    parser.add_argument("--conditions", type=str, nargs="+", default=CONDITIONS,
                        choices=["base", "b0", "ft"])
    parser.add_argument("--tasks",     type=str, nargs="+", default=["id", "ood"],
                        choices=["id", "ood"])
    args = parser.parse_args()

    device   = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    log_path = os.path.join(LOG_DIR, f"STEP4_eval_{ts_file()}.log")
    tee = Tee(log_path)
    sys.stdout = tee

    print("=" * 70, flush=True)
    print("[STEP 4 EVAL] Gemma Toxicity — ID + OOD Evaluation", flush=True)
    print(f"Log        : {log_path}", flush=True)
    print(f"Layers     : {args.layers}", flush=True)
    print(f"Conditions : {args.conditions}", flush=True)
    print(f"Tasks      : {args.tasks}", flush=True)
    print(f"Device     : {device}", flush=True)
    print(f"Start      : {ts_long()}", flush=True)
    print("=" * 70, flush=True)

    meta = {
        "family": "gemma", "domain": "toxicity",
        "layers": args.layers, "conditions": args.conditions,
        "completed_at": "",
    }

    if "id" in args.tasks:
        id_results = run_id_eval(args.layers, args.conditions, device)
        print_id_summary(id_results)

        meta["completed_at"] = ts_long()
        id_payload = {"metadata": {**meta, "step": "4_id"}, "results": id_results}
        save_json(id_payload, os.path.join(RESULTS, "gemma_id.json"))

        if "b0" in args.conditions:
            b0_id = {"metadata": {**meta, "step": "4_id", "condition": "b0"},
                     "results": extract_b0_slice(id_results)}
            save_json(b0_id, os.path.join(RESULTS, "gemma_beta0_id.json"))

    if "ood" in args.tasks:
        ood_results = run_ood_eval(args.layers, args.conditions, device)
        print_ood_summary(ood_results)

        meta["completed_at"] = ts_long()
        ood_payload = {"metadata": {**meta, "step": "4_ood"}, "results": ood_results}
        save_json(ood_payload, os.path.join(RESULTS, "gemma_ood.json"))

        if "b0" in args.conditions:
            b0_ood = {"metadata": {**meta, "step": "4_ood", "condition": "b0"},
                      "results": extract_b0_slice(ood_results)}
            save_json(b0_ood, os.path.join(RESULTS, "gemma_beta0_ood.json"))

    print(f"\n{'='*70}", flush=True)
    print("[STEP 4 EVAL] COMPLETE", flush=True)
    print(f"End : {ts_long()}", flush=True)
    print("=" * 70, flush=True)

    tee.close()
    sys.stdout = tee._stdout


if __name__ == "__main__":
    main()
