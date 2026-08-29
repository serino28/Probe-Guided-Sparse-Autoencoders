"""
LLaMA Sentiment Evaluation — ID + OOD + Causal (all 3 conditions).

Reads `results/sentiment/final_checkpoints_llama.json` (from final training),
then evaluates Base, β=0, and ProbeSAE on pre-extracted activations.
No LLaMA model needed — all activations are in data_raw/sentiment_llama/.

Conditions:
  base  — LlamaScope canonical (sae_checkpoints/llama_8b_L{layer}_LXR/sae.pt)
  b0    — MSE-only fine-tuned   (models/sentiment/llama/llama_L{layer}_B0.0_N100000_E3.pt)
  ft    — ProbeSAE              (models/sentiment/llama/llama_L{layer}_B{beta}_N100000_E{e}.pt)

Metrics per (layer × condition × dataset):
  AUROC, R², L0, MSE

Outputs:
  results/sentiment/llama_sentiment_id.json
  results/sentiment/llama_sentiment_ood.json
  results/sentiment/llama_sentiment_causal.json
  logs/sentiment/SEVAL_llama_<ts>.log

Usage:
  CUDA_VISIBLE_DEVICES=1 python -m evaluation.run_llama_sentiment_eval [--gpu_id 0]
  CUDA_VISIBLE_DEVICES=1 python -m evaluation.run_llama_sentiment_eval --tasks id ood
  CUDA_VISIBLE_DEVICES=1 python -m evaluation.run_llama_sentiment_eval --layers 16 17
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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from probesae.models.load_sae import load_sae
from probesae.eval_utils import (
    compute_l0, compute_mse, compute_r2,
    eval_probe_auroc, get_reconstructions, get_z_sparse, train_probe,
)

LAYERS      = [16, 17, 18, 19]
CONDITIONS  = ["base", "b0", "ft"]
DATA_DIR    = "./data_raw/sentiment_llama"
SAE_DIR     = "./sae_checkpoints"
RESULTS_DIR = "./results/sentiment"
MANIFEST    = os.path.join(RESULTS_DIR, "final_checkpoints_llama.json")
LOG_DIR     = "./logs/sentiment"

K_VALUES     = [1, 2, 3, 5, 10, 20, 30, 50]
OOD_DATASETS = ["amazon_en", "amazon_de", "amazon_es", "amazon_fr", "amazon_ja"]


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


def ts():      return datetime.now().strftime("%H:%M:%S")
def ts_long(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def ts_file(): return datetime.now().strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------------------
# SAE loading
# ---------------------------------------------------------------------------

def load_condition_sae(layer: int, condition: str, manifest: dict, device: str):
    """
    Load SAE for (layer, condition).
    For base: load from sae_checkpoints/.
    For b0/ft: load from manifest ckpt_path via load_sae("llama", ...).
    load_sae handles all three checkpoint variants (raw, direct, TaskGuidedSAE).
    """
    key   = str(layer)

    if condition == "gsae":
        path = f"models/sentiment/llama/llama_L{layer}_GSAE.pt"
        return load_sae("llama", layer, path).to(device)

    entry = manifest.get("checkpoints", {}).get(key, {}).get(condition, {})
    ckpt_path = entry.get("ckpt_path")

    if condition == "base" or not ckpt_path:
        path = os.path.join(SAE_DIR, f"llama_8b_L{layer}_LXR", "sae.pt")
        return load_sae("llama", layer, path).to(device)

    return load_sae("llama", layer, ckpt_path).to(device)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_split(split_name: str, layer: int):
    path = os.path.join(DATA_DIR, f"sentiment_{split_name}_L{layer}.pt")
    d = torch.load(path, map_location="cpu", weights_only=False)
    X = d["activations"].float()
    y = d["labels"]
    if not torch.is_tensor(y):
        y = torch.tensor(y)
    return X, y.float()


def load_ood(ds_key: str, layer: int):
    path = os.path.join(DATA_DIR, f"{ds_key}_L{layer}.pt")
    if not os.path.exists(path):
        return None, None
    d = torch.load(path, map_location="cpu", weights_only=False)
    X = d["activations"].float()
    y = d["labels"]
    if not torch.is_tensor(y):
        y = torch.tensor(y, dtype=torch.float32)
    return X, y.float()


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def eval_one(sae, X_probe, Y_probe, X_eval, Y_eval, device: str) -> dict:
    z_probe = get_z_sparse(sae, X_probe, device=device)
    z_eval  = get_z_sparse(sae, X_eval,  device=device)
    auroc   = eval_probe_auroc(z_probe, Y_probe, z_eval, Y_eval)

    x_recon = get_reconstructions(sae, X_eval, device=device)
    l0  = compute_l0(z_eval)
    r2  = compute_r2(X_eval, x_recon)
    mse = compute_mse(X_eval, x_recon)

    return {"auroc": auroc, "r2": r2, "l0": l0, "mse": mse,
            "n_samples": len(X_eval)}


def save_json(payload: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[{ts()}] → {path}", flush=True)


# ---------------------------------------------------------------------------
# ID evaluation
# ---------------------------------------------------------------------------

def run_id_eval(layers: list, conditions: list, manifest: dict, device: str) -> dict:
    print(f"\n[{ts()}] ===== ID Evaluation =====", flush=True)
    results = {}

    for layer in layers:
        results[str(layer)] = {}
        X_probe, Y_probe = load_split("probe_8k", layer)
        X_test,  Y_test  = load_split("test",     layer)

        for cond in conditions:
            sae = load_condition_sae(layer, cond, manifest, device)
            sae.eval()
            r   = eval_one(sae, X_probe, Y_probe, X_test, Y_test, device)
            results[str(layer)][cond] = r

            print(
                f"  L{layer} {cond:4}: AUROC={r['auroc']:.4f}  "
                f"R²={r['r2']:.4f}  L0={r['l0']:.1f}  MSE={r['mse']:.6f}",
                flush=True,
            )
            sae.cpu(); del sae
            torch.cuda.empty_cache(); gc.collect()

    return results


# ---------------------------------------------------------------------------
# OOD evaluation
# ---------------------------------------------------------------------------

def run_ood_eval(layers: list, conditions: list, manifest: dict, device: str) -> dict:
    print(f"\n[{ts()}] ===== OOD Evaluation =====", flush=True)
    results = {}

    for layer in layers:
        results[str(layer)] = {}
        X_probe, Y_probe = load_split("probe_8k", layer)

        for cond in conditions:
            results[str(layer)][cond] = {}
            sae = load_condition_sae(layer, cond, manifest, device)
            sae.eval()

            z_probe = get_z_sparse(sae, X_probe, device=device)
            probe   = train_probe(z_probe, Y_probe)

            for ds_key in OOD_DATASETS:
                X_ood, Y_ood = load_ood(ds_key, layer)
                if X_ood is None:
                    print(f"  L{layer} {cond} {ds_key}: missing — skip", flush=True)
                    continue

                z_ood   = get_z_sparse(sae, X_ood, device=device)
                x_recon = get_reconstructions(sae, X_ood, device=device)

                probs = probe.predict_proba(z_ood.numpy())[:, 1]
                auroc = float(roc_auc_score(Y_ood.numpy().astype(int), probs))
                l0    = compute_l0(z_ood)
                r2    = compute_r2(X_ood, x_recon)
                mse   = compute_mse(X_ood, x_recon)

                results[str(layer)][cond][ds_key] = {
                    "auroc": auroc, "r2": r2, "mse": mse, "l0": l0,
                    "n_samples": len(X_ood),
                }
                print(
                    f"  L{layer} {cond:4} {ds_key:<12}: "
                    f"AUROC={auroc:.4f}  L0={l0:.1f}",
                    flush=True,
                )

            sae.cpu(); del sae
            torch.cuda.empty_cache(); gc.collect()

    return results


# ---------------------------------------------------------------------------
# Causal evaluation (progressive ablation on OOD)
# ---------------------------------------------------------------------------

def _encode_once(sae, X: torch.Tensor, batch_size=256, device="cuda") -> torch.Tensor:
    parts = []
    for i in range(0, len(X), batch_size):
        xb = X[i:i+batch_size].to(device)
        with torch.no_grad():
            z = sae.encode(xb).cpu()
        parts.append(z)
    return torch.cat(parts, dim=0)


def _select_top_features_differential(sae, X: torch.Tensor, y: torch.Tensor,
                                       k=50, batch_size=256, device="cuda"):
    """Select top-k by (mean_target - mean_non_target) differential."""
    def mean_acts(X_cls):
        act_sum = torch.zeros(sae.W_enc.shape[1])
        count = 0
        for i in range(0, len(X_cls), batch_size):
            xb = X_cls[i:i+batch_size].to(device)
            with torch.no_grad():
                z = sae.encode(xb)
            act_sum += z.sum(dim=0).cpu()
            count += len(xb)
        return act_sum / count

    mean_pos = mean_acts(X[y == 1])
    mean_neg = mean_acts(X[y == 0])
    diff = mean_pos - mean_neg

    top_pos_idx  = torch.argsort(diff, descending=True)[:k].tolist()
    top_pos_diff = diff[top_pos_idx].tolist()
    top_neg_idx  = torch.argsort(diff, descending=False)[:k].tolist()
    top_neg_diff = diff[top_neg_idx].tolist()
    return top_pos_idx, top_pos_diff, top_neg_idx, top_neg_diff


def _progressive_ablation(probe, X: torch.Tensor, y: torch.Tensor,
                            sae, top_idx: list, device="cuda",
                            invert_masks: bool = False) -> dict:
    y_np  = y.numpy().astype(int)
    X_np  = X.numpy()

    baseline_probs  = probe.predict_proba(X_np)[:, 1]
    baseline_preds  = probe.predict(X_np)
    baseline_logits = probe.decision_function(X_np)
    try:
        baseline_auroc = float(roc_auc_score(y_np, baseline_probs))
    except ValueError:
        baseline_auroc = float("nan")

    z     = _encode_once(sae, X, device=device)
    W_dec = sae.W_dec.detach().cpu()

    ablation_results = {}
    for k in K_VALUES:
        feat     = top_idx[:k]
        X_abl    = X - z[:, feat] @ W_dec[feat, :]
        X_abl_np = X_abl.numpy()

        probs  = probe.predict_proba(X_abl_np)[:, 1]
        preds  = probe.predict(X_abl_np)
        logits = probe.decision_function(X_abl_np)

        try:
            auroc = float(roc_auc_score(y_np, probs))
        except ValueError:
            auroc = float("nan")

        if invert_masks:
            tp_mask = (y_np == 0) & (baseline_preds == 0)
            tn_mask = (y_np == 1) & (baseline_preds == 1)
            tp_cnt  = int(tp_mask.sum())
            tn_cnt  = int(tn_mask.sum())
            flip_tp = float(((preds==1) & tp_mask).sum()/tp_cnt) if tp_cnt else 0.0
            flip_tn = float(((preds==0) & tn_mask).sum()/tn_cnt) if tn_cnt else 0.0
        else:
            tp_mask = (y_np == 1) & (baseline_preds == 1)
            tn_mask = (y_np == 0) & (baseline_preds == 0)
            tp_cnt  = int(tp_mask.sum())
            tn_cnt  = int(tn_mask.sum())
            flip_tp = float(((preds==0) & tp_mask).sum()/tp_cnt) if tp_cnt else 0.0
            flip_tn = float(((preds==1) & tn_mask).sum()/tn_cnt) if tn_cnt else 0.0

        ablation_results[str(k)] = {
            "auroc":        auroc,
            "auroc_drop":   baseline_auroc - auroc,
            "mean_logit":   float(logits.mean()),
            "logit_drop":   float(baseline_logits.mean()) - float(logits.mean()),
            "flip_rate":    float((preds != baseline_preds).mean()),
            "flip_rate_tp": flip_tp,
            "flip_rate_tn": flip_tn,
            "accuracy":     float((preds == y_np).mean()),
        }

    return {
        "baseline": {
            "auroc":      baseline_auroc,
            "mean_logit": float(baseline_logits.mean()),
            "accuracy":   float((baseline_preds == y_np).mean()),
        },
        "k_values":         K_VALUES,
        "ablation_results": ablation_results,
    }


def run_causal_eval(layers: list, conditions: list, manifest: dict, device: str) -> dict:
    print(f"\n[{ts()}] ===== Causal Evaluation =====", flush=True)
    causal_dir = os.path.join(RESULTS_DIR, "llama_sentiment_causal")
    os.makedirs(causal_dir, exist_ok=True)
    all_results = {}

    for layer in layers:
        X_test, Y_test = load_split("test", layer)
        all_results[str(layer)] = {}

        for cond in conditions:
            sae = load_condition_sae(layer, cond, manifest, device)
            sae.eval()

            top_pos_idx, top_pos_diff, top_neg_idx, top_neg_diff = \
                _select_top_features_differential(
                    sae, X_test, Y_test, k=50, device=device
                )

            probe = LogisticRegression(max_iter=1000, solver="lbfgs",
                                       n_jobs=-1, C=1.0)
            probe.fit(X_test.numpy(), Y_test.numpy().astype(int))

            cell = {
                "metadata": {
                    "family": "llama", "layer": layer, "sae_type": cond,
                    "k_values": K_VALUES, "selection_k": 50,
                    "selection_criterion": "differential_mean_target_minus_non_target",
                    "timestamp": datetime.now().isoformat(),
                },
                "feature_selection": {
                    "top_pos_indices": top_pos_idx,
                    "top_pos_diff":    top_pos_diff,
                    "top_neg_indices": top_neg_idx,
                    "top_neg_diff":    top_neg_diff,
                },
                "datasets": {},
            }

            for ds_key in OOD_DATASETS:
                X_ood, Y_ood = load_ood(ds_key, layer)
                if X_ood is None:
                    continue
                res_pos = _progressive_ablation(
                    probe, X_ood, Y_ood, sae, top_pos_idx,
                    device=device, invert_masks=False
                )
                res_neg = _progressive_ablation(
                    probe, X_ood, Y_ood, sae, top_neg_idx,
                    device=device, invert_masks=True
                )
                cell["datasets"][ds_key] = {
                    "direction_pos": res_pos,
                    "direction_neg": res_neg,
                }
                bl   = res_pos["baseline"]["auroc"]
                drop = res_pos["ablation_results"].get("50", {}).get("auroc_drop", float("nan"))
                print(
                    f"  L{layer} {cond:4} {ds_key:<12}: "
                    f"baseline={bl:.4f}  pos_drop@50={drop:+.4f}",
                    flush=True,
                )

            all_results[str(layer)][cond] = cell

            cell_path = os.path.join(
                causal_dir, f"llama_L{layer}_{cond}_sentiment_causal.json"
            )
            with open(cell_path, "w") as f:
                json.dump(cell, f, indent=2)

            sae.cpu(); del sae, probe
            torch.cuda.empty_cache(); gc.collect()

    return all_results


# ---------------------------------------------------------------------------
# Summary printers
# ---------------------------------------------------------------------------

def print_id_summary(id_results: dict):
    print(f"\n[{ts()}] --- ID summary ---", flush=True)
    print(f"{'Layer':>5}  {'Cond':>4}  {'AUROC':>7}  {'R²':>7}  {'L0':>6}  {'MSE':>10}",
          flush=True)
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
    parser.add_argument("--gpu_id",     type=int, default=0)
    parser.add_argument("--layers",     type=int, nargs="+", default=LAYERS)
    parser.add_argument("--conditions", type=str, nargs="+", default=CONDITIONS,
                        choices=["base", "b0", "ft", "gsae"])
    parser.add_argument("--tasks",      type=str, nargs="+",
                        default=["id", "ood", "causal"],
                        choices=["id", "ood", "causal"])
    args = parser.parse_args()

    device   = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    log_path = os.path.join(LOG_DIR, f"SEVAL_llama_{ts_file()}.log")
    tee = Tee(log_path)
    sys.stdout = tee

    print("=" * 70, flush=True)
    print("[SEVAL LLAMA] LLaMA Sentiment Evaluation", flush=True)
    print(f"Log        : {log_path}", flush=True)
    print(f"Layers     : {args.layers}", flush=True)
    print(f"Conditions : {args.conditions}", flush=True)
    print(f"Tasks      : {args.tasks}", flush=True)
    print(f"Device     : {device}", flush=True)
    print(f"Start      : {ts_long()}", flush=True)
    print("=" * 70, flush=True)

    if not os.path.exists(MANIFEST):
        print(f"WARNING: {MANIFEST} not found — using default SAE paths.", flush=True)
        manifest = {"checkpoints": {}}
    else:
        with open(MANIFEST) as f:
            manifest = json.load(f)

    meta = {
        "family": "llama", "domain": "sentiment",
        "layers": args.layers, "conditions": args.conditions,
    }

    if "id" in args.tasks:
        id_results = run_id_eval(args.layers, args.conditions, manifest, device)
        print_id_summary(id_results)
        save_json(
            {"metadata": {**meta, "step": "id", "completed_at": ts_long()},
             "results": id_results},
            os.path.join(RESULTS_DIR, "llama_sentiment_id.json"),
        )

    if "ood" in args.tasks:
        ood_results = run_ood_eval(args.layers, args.conditions, manifest, device)
        print_ood_summary(ood_results)
        save_json(
            {"metadata": {**meta, "step": "ood", "completed_at": ts_long()},
             "results": ood_results},
            os.path.join(RESULTS_DIR, "llama_sentiment_ood.json"),
        )

    if "causal" in args.tasks:
        causal_results = run_causal_eval(args.layers, args.conditions, manifest, device)
        save_json(
            {"metadata": {**meta, "step": "causal",
                          "k_values": K_VALUES, "completed_at": ts_long()},
             "results": causal_results},
            os.path.join(RESULTS_DIR, "llama_sentiment_causal.json"),
        )

    print(f"\n{'='*70}", flush=True)
    print("[SEVAL LLAMA] COMPLETE", flush=True)
    print(f"End : {ts_long()}", flush=True)
    print("=" * 70, flush=True)

    tee.close()
    sys.stdout = tee._s


if __name__ == "__main__":
    main()
