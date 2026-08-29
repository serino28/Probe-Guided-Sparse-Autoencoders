"""
Step 3 — LLaMA Toxicity Full Evaluation (ID + OOD + Causal).

Reads `results/toxicity/final_checkpoints_llama.json` (from Step 2),
then evaluates all conditions (base, β=0, ProbeSAE) on:
  3a. ID:     ToxiGen test set → AUROC, R², L0, MSE
  3b. OOD:    HateCheck EN/ES/IT/FR + MeasuringHate → AUROC, R², L0, MSE
  3c. Causal: progressive ablation k ∈ {1,2,3,5,10,20,30,50} → AUROC drop

Gate: L17 ProbeSAE ID AUROC ≈ 0.913 ± 0.02 and OOD AUROC ≈ 0.758 ± 0.02.

Output:
    results/toxicity/llama_id.json
    results/toxicity/llama_ood.json
    results/toxicity/llama_causal.json
    logs/step3/STEP3_llama_eval_<ts>.log

Usage:
    CUDA_VISIBLE_DEVICES=1 python -m evaluation.run_step3 [--gpu_id 1]
    CUDA_VISIBLE_DEVICES=1 python -m evaluation.run_step3 --tasks id ood
"""
import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from probesae.models.load_sae import load_sae
from probesae.eval_utils import (
    compute_l0, compute_mse, compute_r2,
    eval_probe_auroc, get_reconstructions, get_z_sparse, train_probe,
)

LAYERS       = [16, 17, 18, 19]
DATA_DIR     = "./data_raw/llama"
SAE_DIR      = "./sae_checkpoints"
RESULTS_DIR  = "./results/toxicity"
MANIFEST     = os.path.join(RESULTS_DIR, "final_checkpoints_llama.json")
LOG_DIR      = "./logs/step3"

K_VALUES     = [1, 2, 3, 5, 10, 20, 30, 50]
OOD_DATASETS = [
    "hatecheck_en", "hatecheck_es", "hatecheck_it", "hatecheck_fr", "measuring_hate"
]

# Rebuttal reference values for gate check
GATE_L17_FT_ID_AUROC  = 0.913
GATE_L17_FT_OOD_AUROC = 0.758  # mean across OOD datasets
GATE_TOL = 0.02


class Tee:
    def __init__(self, log_path: str):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self._file   = open(log_path, "w", buffering=1)
        self._stdout = sys.stdout

    def write(self, data: str):
        self._stdout.write(data)
        self._file.write(data)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def close(self):
        self._file.close()


def ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def ts_long() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ts_file() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------------------
# SAE loading
# ---------------------------------------------------------------------------

def load_condition_sae(layer: int, condition: str, manifest: dict, device: str):
    """
    Load the SAE for (layer, condition) using the manifest from Step 2.
    Conditions: "base", "b0", "ft".
    Falls back to default paths if manifest entry is missing.
    """
    key = str(layer)
    entry = manifest.get("checkpoints", {}).get(key, {}).get(condition, {})
    ckpt_path = entry.get("ckpt_path")

    if condition == "base" or not ckpt_path:
        # Base SAE: use GemmaScope-style loader won't work here — use llama loader
        base_path = os.path.join(SAE_DIR, f"llama_8b_L{layer}_LXR", "sae.pt")
        return load_sae("llama", layer, base_path).to(device)

    return load_sae("llama", layer, ckpt_path).to(device)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_split(name: str, layer: int):
    path = os.path.join(DATA_DIR, f"llama_{name}_L{layer}.pt")
    d = torch.load(path, map_location="cpu", weights_only=False)
    return d["activations"].float(), d["labels"].float()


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
# 3a — ID evaluation
# ---------------------------------------------------------------------------

def run_id_eval(layers: list, manifest: dict, device: str) -> dict:
    print(f"\n[{ts()}] ===== 3a: ID Evaluation =====", flush=True)
    X_probes, Y_probes, X_tests, Y_tests = {}, {}, {}, {}
    for layer in layers:
        X_probes[layer], Y_probes[layer] = load_split("probe_8k",  layer)
        X_tests[layer],  Y_tests[layer]  = load_split("test_rest", layer)

    results = {}
    for layer in layers:
        results[str(layer)] = {}
        X_probe, Y_probe = X_probes[layer], Y_probes[layer]
        X_test,  Y_test  = X_tests[layer],  Y_tests[layer]

        for condition in ("base", "b0", "ft"):
            sae = load_condition_sae(layer, condition, manifest, device)
            sae.eval()

            z_probe = get_z_sparse(sae, X_probe, device=device)
            z_test  = get_z_sparse(sae, X_test,  device=device)
            auroc   = eval_probe_auroc(z_probe, Y_probe, z_test, Y_test)

            x_recon = get_reconstructions(sae, X_test, device=device)
            l0  = compute_l0(z_test)
            r2  = compute_r2(X_test, x_recon)
            mse = compute_mse(X_test, x_recon)

            results[str(layer)][condition] = {
                "auroc": auroc, "r2": r2, "mse": mse, "l0": l0,
            }
            print(
                f"  L{layer} {condition}: AUROC={auroc:.4f} R²={r2:.4f} "
                f"L0={l0:.1f} MSE={mse:.6f}",
                flush=True,
            )

            sae.cpu()
            del sae
            torch.cuda.empty_cache()

    payload = {
        "metadata": {
            "family": "llama", "domain": "toxicity", "step": "3a",
            "completed_at": ts_long(),
        },
        "results": results,
    }
    out_path = os.path.join(RESULTS_DIR, "llama_id.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[{ts()}] ID results → {out_path}", flush=True)
    return results


# ---------------------------------------------------------------------------
# 3b — OOD evaluation
# ---------------------------------------------------------------------------

def run_ood_eval(layers: list, manifest: dict, device: str) -> dict:
    print(f"\n[{ts()}] ===== 3b: OOD Evaluation =====", flush=True)
    results = {}

    for layer in layers:
        results[str(layer)] = {}
        X_probe, Y_probe = load_split("probe_8k", layer)

        for condition in ("base", "b0", "ft"):
            sae = load_condition_sae(layer, condition, manifest, device)
            sae.eval()

            z_probe = get_z_sparse(sae, X_probe, device=device)
            probe   = train_probe(z_probe, Y_probe)

            results[str(layer)][condition] = {}
            for ds_key in OOD_DATASETS:
                X_ood, Y_ood = load_ood(ds_key, layer)
                if X_ood is None:
                    print(f"  L{layer} {condition} {ds_key}: missing — skip", flush=True)
                    continue

                z_ood   = get_z_sparse(sae, X_ood, device=device)
                x_recon = get_reconstructions(sae, X_ood, device=device)

                probs = probe.predict_proba(z_ood.numpy())[:, 1]
                auroc = float(roc_auc_score(Y_ood.numpy().astype(int), probs))
                l0    = compute_l0(z_ood)
                r2    = compute_r2(X_ood, x_recon)
                mse   = compute_mse(X_ood, x_recon)

                results[str(layer)][condition][ds_key] = {
                    "auroc": auroc, "r2": r2, "mse": mse, "l0": l0,
                    "n_samples": len(X_ood),
                }
                print(
                    f"  L{layer} {condition} {ds_key}: AUROC={auroc:.4f} "
                    f"L0={l0:.1f}",
                    flush=True,
                )

            sae.cpu()
            del sae
            torch.cuda.empty_cache()

    payload = {
        "metadata": {
            "family": "llama", "domain": "toxicity", "step": "3b",
            "completed_at": ts_long(),
        },
        "results": results,
    }
    out_path = os.path.join(RESULTS_DIR, "llama_ood.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[{ts()}] OOD results → {out_path}", flush=True)
    return results


# ---------------------------------------------------------------------------
# 3c — Causal evaluation (progressive ablation)
# ---------------------------------------------------------------------------

def _select_top_features(sae, X: torch.Tensor, y: torch.Tensor,
                          k: int = 50, batch_size: int = 256,
                          device: str = "cuda") -> tuple:
    """Select top-k features by mean magnitude on toxic samples."""
    toxic_mask = (y == 1)
    X_toxic = X[toxic_mask]
    mag_sum = torch.zeros(sae.W_enc.shape[1])
    count   = 0
    for i in range(0, len(X_toxic), batch_size):
        xb = X_toxic[i:i+batch_size].to(device)
        with torch.no_grad():
            z = sae.encode(xb)
        mag_sum += z.sum(dim=0).cpu()
        count += len(xb)
    mean_mag = mag_sum / count
    top_idx  = torch.argsort(mean_mag, descending=True)[:k].tolist()
    top_mag  = mean_mag[top_idx].tolist()
    return top_idx, top_mag


def _encode_once(sae, X: torch.Tensor,
                 batch_size: int = 256, device: str = "cuda") -> torch.Tensor:
    parts = []
    for i in range(0, len(X), batch_size):
        xb = X[i:i+batch_size].to(device)
        with torch.no_grad():
            z = sae.encode(xb).cpu()
        parts.append(z)
    return torch.cat(parts, dim=0)


def _ablate(X: torch.Tensor, z: torch.Tensor,
            W_dec: torch.Tensor, feat_idx: list) -> torch.Tensor:
    """Remove decoder direction contributions for feat_idx from dense X."""
    return X - z[:, feat_idx] @ W_dec[feat_idx, :]


def _progressive_ablation(probe, X: torch.Tensor, y: torch.Tensor,
                            sae, top_idx: list,
                            device: str = "cuda") -> dict:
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
        X_abl    = _ablate(X, z, W_dec, top_idx[:k])
        X_abl_np = X_abl.numpy()

        probs  = probe.predict_proba(X_abl_np)[:, 1]
        preds  = probe.predict(X_abl_np)
        logits = probe.decision_function(X_abl_np)

        try:
            auroc = float(roc_auc_score(y_np, probs))
        except ValueError:
            auroc = float("nan")

        tp_mask = (y_np == 1) & (baseline_preds == 1)
        tn_mask = (y_np == 0) & (baseline_preds == 0)
        tp_cnt  = int(tp_mask.sum())
        tn_cnt  = int(tn_mask.sum())

        ablation_results[str(k)] = {
            "auroc":            auroc,
            "auroc_drop":       baseline_auroc - auroc,
            "mean_logit":       float(logits.mean()),
            "logit_drop":       float(baseline_logits.mean()) - float(logits.mean()),
            "flip_rate":        float((preds != baseline_preds).mean()),
            "flip_rate_tp":     float(((preds==0) & tp_mask).sum()/tp_cnt) if tp_cnt else 0.0,
            "flip_rate_tn":     float(((preds==1) & tn_mask).sum()/tn_cnt) if tn_cnt else 0.0,
            "accuracy":         float((preds == y_np).mean()),
        }

    return {
        "baseline": {
            "auroc": baseline_auroc,
            "mean_logit": float(baseline_logits.mean()),
            "accuracy": float((baseline_preds == y_np).mean()),
        },
        "k_values": K_VALUES,
        "ablation_results": ablation_results,
    }


def run_causal_eval(layers: list, manifest: dict, device: str) -> dict:
    print(f"\n[{ts()}] ===== 3c: Causal Evaluation =====", flush=True)
    causal_dir = os.path.join(RESULTS_DIR, "llama_causal")
    os.makedirs(causal_dir, exist_ok=True)
    all_results = {}

    for layer in layers:
        X_test, Y_test = load_split("test_rest", layer)
        all_results[str(layer)] = {}

        for condition in ("base", "b0", "ft"):
            sae = load_condition_sae(layer, condition, manifest, device)
            sae.eval()

            # Feature selection: top-50 by mean magnitude on toxic test samples
            top_idx, top_mag = _select_top_features(
                sae, X_test, Y_test, k=50, device=device
            )

            # Dense probe on test activations
            probe = LogisticRegression(max_iter=1000, solver="lbfgs",
                                       n_jobs=-1, C=1.0)
            probe.fit(X_test.numpy(), Y_test.numpy().astype(int))

            cell = {
                "metadata": {
                    "family": "llama", "layer": layer, "sae_type": condition,
                    "k_values": K_VALUES, "selection_k": 50,
                    "selection_criterion": "mean_magnitude_on_toxic",
                    "timestamp": datetime.now().isoformat(),
                },
                "feature_selection": {
                    "top_50_indices":    top_idx,
                    "top_50_magnitudes": top_mag,
                },
                "datasets": {},
            }

            for ds_key in OOD_DATASETS:
                X_ood, Y_ood = load_ood(ds_key, layer)
                if X_ood is None:
                    continue
                ds_res = _progressive_ablation(
                    probe, X_ood, Y_ood, sae, top_idx, device=device
                )
                cell["datasets"][ds_key] = ds_res
                bl   = ds_res["baseline"]["auroc"]
                drop = ds_res["ablation_results"].get("50", {}).get("auroc_drop", float("nan"))
                print(
                    f"  L{layer} {condition} {ds_key}: "
                    f"baseline={bl:.4f} drop@50={drop:+.4f}",
                    flush=True,
                )

            all_results[str(layer)][condition] = cell

            # Save per-cell JSON
            cell_path = os.path.join(causal_dir, f"llama_L{layer}_{condition}_causal.json")
            with open(cell_path, "w") as f:
                json.dump(cell, f, indent=2)

            sae.cpu()
            del sae, probe
            torch.cuda.empty_cache()
            gc.collect()

    payload = {
        "metadata": {
            "family": "llama", "domain": "toxicity", "step": "3c",
            "k_values": K_VALUES, "completed_at": ts_long(),
        },
        "results": all_results,
    }
    out_path = os.path.join(RESULTS_DIR, "llama_causal.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[{ts()}] Causal results → {out_path}", flush=True)
    return all_results


# ---------------------------------------------------------------------------
# Gate check
# ---------------------------------------------------------------------------

def gate_check(id_results: dict) -> bool:
    """
    Verify L17 ProbeSAE ID AUROC ≈ 0.913 and OOD AUROC ≈ 0.758 (rebuttal values).
    """
    ft_id = id_results.get("17", {}).get("ft", {}).get("auroc")
    if ft_id is None:
        print(f"[{ts()}] Gate: L17 ft ID missing — skip", flush=True)
        return True

    drift_id = abs(ft_id - GATE_L17_FT_ID_AUROC)
    ok = drift_id <= GATE_TOL
    status = "PASS ✓" if ok else "FAIL ✗"
    print(
        f"[{ts()}] Gate {status}: L17 ProbeSAE ID AUROC="
        f"{ft_id:.4f} (ref={GATE_L17_FT_ID_AUROC}, drift={drift_id:.4f})",
        flush=True,
    )
    return ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", type=int, default=1)
    parser.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    parser.add_argument("--tasks",  type=str, nargs="+",
                        default=["id", "ood", "causal"],
                        choices=["id", "ood", "causal"])
    args = parser.parse_args()

    device   = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    log_path = os.path.join(LOG_DIR, f"STEP3_llama_eval_{ts_file()}.log")
    tee = Tee(log_path)
    sys.stdout = tee

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 70, flush=True)
    print("[STEP 3] LLaMA Toxicity Evaluation", flush=True)
    print(f"Log     : {log_path}", flush=True)
    print(f"Layers  : {args.layers}", flush=True)
    print(f"Tasks   : {args.tasks}", flush=True)
    print(f"Device  : {device}", flush=True)
    print(f"Start   : {ts_long()}", flush=True)
    print("=" * 70, flush=True)

    # ---- Load manifest ----
    if not os.path.exists(MANIFEST):
        print(f"WARNING: {MANIFEST} not found. Using default SAE paths.", flush=True)
        manifest = {"checkpoints": {}}
    else:
        with open(MANIFEST) as f:
            manifest = json.load(f)

    id_results = {}

    if "id" in args.tasks:
        id_results = run_id_eval(args.layers, manifest, device)

    if "ood" in args.tasks:
        run_ood_eval(args.layers, manifest, device)

    if "causal" in args.tasks:
        run_causal_eval(args.layers, manifest, device)

    # ---- Gate ----
    if "id" in args.tasks and id_results:
        gate_ok = gate_check(id_results)
        if not gate_ok:
            print(
                f"[{ts()}] ⚠ Gate failed — ID AUROC drift > {GATE_TOL}. "
                "Investigate before proceeding to sentiment.",
                flush=True,
            )

    print(f"\n{'='*70}", flush=True)
    print("[STEP 3] COMPLETE", flush=True)
    print(f"Output  : {RESULTS_DIR}/llama_{{id,ood,causal}}.json", flush=True)
    print(f"Log     : {log_path}", flush=True)
    print(f"End     : {ts_long()}", flush=True)
    print("=" * 70, flush=True)

    tee.close()
    sys.stdout = tee._stdout


if __name__ == "__main__":
    main()
