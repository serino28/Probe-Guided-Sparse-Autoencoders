"""
Causal STEERING via probe readout (sufficiency dual of causal ablation).

Protocol — per cell (family × domain × layer × sae × dataset × direction × k):

  Causal ablation tests NECESSITY:
    X_abl = X − z[:, top_k] @ W_dec[top_k, :]   (subtract feature reconstruction)
    probe(X_abl) → flip rate

  This script tests SUFFICIENCY:
    For each non-target sample, push its top_k feature activations up to the
    typical level on target samples:
       delta_i = z_target_mean[top_k] − z_self_i[top_k]
       X_steer_i = X_i + delta_i @ W_dec[top_k, :]
    probe(X_steer) → flip rate

  Direction A (sufficiency for class 1): take y=0 samples, push top_pos features
    up to mean-on-y=1. Measure flip rate TN → TP.
  Direction B (sufficiency for class 0): take y=1 samples, push top_neg features
    up to mean-on-y=0. Measure flip rate TP → TN.

  Whole-dataset evaluation — no subsampling, no α tuning, no LLM forward pass.
  Mathematically dual to the causal ablation (`evaluation/causal_eval.py`,
  `evaluation/causal_gemma.py`, `run_*_sentiment_eval.py --tasks causal`).

Output: results/{domain}/{family}_steering_probe.json

Usage:
  CUDA_VISIBLE_DEVICES=0 python -m evaluation.run_steering_probe \
      --family llama --domain toxicity --gpu_id 0
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from probesae.models.load_sae import load_sae


# ========================= Configuration =========================

LAYERS = {
    ("llama", "toxicity"):  [16, 17, 18, 19],
    ("llama", "sentiment"): [16, 17, 18, 19],
    ("gemma", "toxicity"):  [13, 16, 24, 25],
    ("gemma", "sentiment"): [22, 23, 24, 25],
}

DATASETS = {
    "toxicity":  ["hatecheck_en", "hatecheck_es", "hatecheck_it", "hatecheck_fr", "measuring_hate"],
    "sentiment": ["amazon_en", "amazon_de", "amazon_es", "amazon_fr", "amazon_ja"],
}

ACT_DIR = {
    ("llama", "toxicity"):  "./data_raw/llama",
    ("llama", "sentiment"): "./data_raw/sentiment_llama",
    ("gemma", "toxicity"):  "./data_raw/gemma",
    ("gemma", "sentiment"): "./data_raw/sentiment_gemma",
}

PROBE_TRAIN_FILE = {
    ("llama", "toxicity"):  "llama_test_rest_L{layer}.pt",
    ("gemma", "toxicity"):  "gemma_test_rest_L{layer}.pt",
    ("llama", "sentiment"): "sentiment_probe_8k_L{layer}.pt",
    ("gemma", "sentiment"): "sentiment_probe_8k_L{layer}.pt",
}

GEMMA_TOX_CKPT = {
    "base": "./sae_checkpoints/gemma_2b_L{layer}/sae.pt",
    "b0":   "./models/toxicity/gemma/gemma_L{layer}_B0.0_N100000_E5.pt",
    "ft":   "./models/toxicity/gemma/gemma_L{layer}_B1.0_N100000.pt",
}

MANIFEST_PATH = {
    ("llama", "toxicity"):  "./results/toxicity/final_checkpoints_llama.json",
    ("llama", "sentiment"): "./results/sentiment/final_checkpoints_llama.json",
    ("gemma", "sentiment"): "./results/sentiment/final_checkpoints_gemma.json",
}

K_VALS = [1, 2, 3, 5, 10, 20, 30, 50]


# ========================= Logging =========================

def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str):
    print(f"[{ts()}] {msg}", flush=True)


# ========================= Checkpoint resolution =========================

def resolve_ckpt(family: str, domain: str, layer: int, cond: str) -> str:
    if cond == "gsae":
        return f"./models/{domain}/{family}/{family}_L{layer}_GSAE.pt"
    if family == "gemma" and domain == "toxicity":
        return GEMMA_TOX_CKPT[cond].format(layer=layer)
    mpath = MANIFEST_PATH.get((family, domain))
    if mpath and os.path.exists(mpath):
        m = json.load(open(mpath))
        entry = m.get("checkpoints", {}).get(str(layer), {}).get(cond, {})
        if isinstance(entry, dict):
            return entry.get("ckpt_path")
        return entry
    raise RuntimeError(f"No checkpoint path resolvable for {family}/{domain}/L{layer}/{cond}")


# ========================= Data loading =========================

def load_probe_train(family: str, domain: str, layer: int):
    fname = PROBE_TRAIN_FILE[(family, domain)].format(layer=layer)
    path = os.path.join(ACT_DIR[(family, domain)], fname)
    d = torch.load(path, map_location="cpu", weights_only=False)
    X = d["activations"].float()
    y = d["labels"]
    if not torch.is_tensor(y):
        y = torch.tensor(y)
    return X, y.long()


def load_ood(family: str, domain: str, dataset: str, layer: int):
    path = os.path.join(ACT_DIR[(family, domain)], f"{dataset}_L{layer}.pt")
    if not os.path.exists(path):
        return None, None
    d = torch.load(path, map_location="cpu", weights_only=False)
    X = d["activations"].float()
    y = d["labels"]
    if not torch.is_tensor(y):
        y = torch.tensor(y)
    return X, y.long()


def train_probe(X_train: torch.Tensor, y_train: torch.Tensor):
    probe = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)
    probe.fit(X_train.numpy(), y_train.numpy().astype(int))
    return probe


def probe_predict(probe, X: torch.Tensor):
    """Returns (logits, preds, probas) using sklearn probe."""
    Xn = X.detach().cpu().numpy() if torch.is_tensor(X) else X
    logits = probe.decision_function(Xn)        # (N,)
    preds  = (logits > 0).astype(int)
    probas = 1.0 / (1.0 + np.exp(-logits))      # sigmoid
    return logits, preds, probas


# ========================= SAE encoding =========================

@torch.no_grad()
def encode_full(sae, X: torch.Tensor, batch_size: int = 256, device: str = "cuda"):
    """Encode all samples through SAE → (N, d_sae) on CPU."""
    sae = sae.to(device).eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = X[i:i+batch_size].to(device).float()
        z  = sae.encode(xb)
        out.append(z.cpu())
    return torch.cat(out, dim=0)


# ========================= Steering core =========================

def select_top_features(z: torch.Tensor, y: torch.Tensor, k_max: int = 50):
    """Differential selection on the OOD dataset (same as causal_eval)."""
    mp = z[y == 1].mean(dim=0)
    mn = z[y == 0].mean(dim=0)
    diff = mp - mn
    top_pos = torch.argsort(diff, descending=True)[:k_max].tolist()
    top_neg = torch.argsort(diff, descending=False)[:k_max].tolist()
    return top_pos, top_neg, mp, mn


def steering_intervention(X: torch.Tensor, z: torch.Tensor,
                          feat_indices: list, z_target_mean: torch.Tensor,
                          W_dec: torch.Tensor):
    """
    Push the top_k features of each sample up to z_target_mean.
    X         : (N, d_model)
    z         : (N, d_sae)
    feat_indices : list of k feature indices
    z_target_mean : (d_sae,) typical class-target activation
    W_dec     : (d_sae, d_model)

    Returns X_steer = X + delta @ W_dec[feat_indices, :],
    where delta = (z_target_mean[feat] - z[:, feat])  →  (N, k).
    """
    z_self = z[:, feat_indices]                                # (N, k)
    z_targ = z_target_mean[feat_indices].unsqueeze(0)           # (1, k)
    delta  = z_targ - z_self                                    # (N, k)
    W_sel  = W_dec[feat_indices, :].float()                     # (k, d_model)
    return X.float() + delta.float() @ W_sel


def evaluate_steering(X: torch.Tensor, y: torch.Tensor, z: torch.Tensor,
                      probe, W_dec: torch.Tensor,
                      top_pos: list, top_neg: list,
                      z_mean_pos: torch.Tensor, z_mean_neg: torch.Tensor,
                      k_values: list):
    """
    Returns a dict: { 'direction_pos': {baseline, k_results...},
                      'direction_neg': {baseline, k_results...} }

    Direction A (sufficiency for class 1): inject top_pos into y=0 samples,
        measure flip TN → TP.
    Direction B (sufficiency for class 0): inject top_neg into y=1 samples,
        measure flip TP → TN.

    Metric per k:
        baseline AUROC over the relevant subset (y=0 for A, y=1 for B is degenerate;
        we report full-set AUROC over (X, y) with steered representations replacing
        the relevant rows).
        flip_rate_target = (# baseline-correct samples that flip) / (# baseline-correct samples)
        plus mean probe probability shift on the steered subset.
    """
    # Baseline (full-dataset) predictions
    base_logit, base_pred, base_prob = probe_predict(probe, X)
    y_np = y.cpu().numpy()
    base_auroc = float(roc_auc_score(y_np, base_prob))
    base_tn_mask = (y_np == 0) & (base_pred == 0)
    base_tp_mask = (y_np == 1) & (base_pred == 1)

    base_summary = {
        "auroc":     base_auroc,
        "accuracy":  float((base_pred == y_np).mean()),
        "p_yes_on_neg":  float(base_prob[y_np == 0].mean()),
        "p_yes_on_pos":  float(base_prob[y_np == 1].mean()),
        "tn_count":  int(base_tn_mask.sum()),
        "tp_count":  int(base_tp_mask.sum()),
        "n_neg":     int((y_np == 0).sum()),
        "n_pos":     int((y_np == 1).sum()),
    }

    out = {
        "direction_pos": {"baseline": base_summary, "k_results": {}},
        "direction_neg": {"baseline": base_summary, "k_results": {}},
    }

    # ----------------- Direction A: top_pos → y=0 samples -----------------
    X_neg = X[y == 0]
    z_neg = z[y == 0]
    for k in k_values:
        feat = top_pos[:k]
        X_steer_neg = steering_intervention(X_neg, z_neg, feat, z_mean_pos, W_dec)
        # Build full X with steered y=0 rows for AUROC over all samples
        X_full = X.clone().float()
        X_full[y == 0] = X_steer_neg
        logit_full, pred_full, prob_full = probe_predict(probe, X_full)
        auroc_full = float(roc_auc_score(y_np, prob_full))

        # Flip rate among baseline-correct y=0 samples (TN → TP)
        neg_pred = pred_full[y_np == 0]
        neg_base_pred = base_pred[y_np == 0]
        tn_base = (neg_base_pred == 0)
        flips   = (neg_pred == 1) & tn_base
        flip_rate = float(flips.sum() / max(tn_base.sum(), 1))

        prob_shift = float(prob_full[y_np == 0].mean() - base_prob[y_np == 0].mean())

        out["direction_pos"]["k_results"][str(k)] = {
            "auroc":           auroc_full,
            "auroc_drop":      float(base_auroc - auroc_full),
            "flip_rate_tn_to_tp": flip_rate,
            "delta_p_on_neg":  prob_shift,
            "p_yes_on_neg":    float(prob_full[y_np == 0].mean()),
        }

    # ----------------- Direction B: top_neg → y=1 samples -----------------
    X_pos = X[y == 1]
    z_pos = z[y == 1]
    for k in k_values:
        feat = top_neg[:k]
        X_steer_pos = steering_intervention(X_pos, z_pos, feat, z_mean_neg, W_dec)
        X_full = X.clone().float()
        X_full[y == 1] = X_steer_pos
        logit_full, pred_full, prob_full = probe_predict(probe, X_full)
        auroc_full = float(roc_auc_score(y_np, prob_full))

        pos_pred = pred_full[y_np == 1]
        pos_base_pred = base_pred[y_np == 1]
        tp_base = (pos_base_pred == 1)
        flips   = (pos_pred == 0) & tp_base
        flip_rate = float(flips.sum() / max(tp_base.sum(), 1))

        prob_shift = float(prob_full[y_np == 1].mean() - base_prob[y_np == 1].mean())

        out["direction_neg"]["k_results"][str(k)] = {
            "auroc":           auroc_full,
            "auroc_drop":      float(base_auroc - auroc_full),
            "flip_rate_tp_to_tn": flip_rate,
            "delta_p_on_pos":  prob_shift,
            "p_yes_on_pos":    float(prob_full[y_np == 1].mean()),
        }

    return out


# ========================= Main =========================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--family",     choices=["llama","gemma"], required=True)
    p.add_argument("--domain",     choices=["toxicity","sentiment"], required=True)
    p.add_argument("--gpu_id",     type=int, default=0)
    p.add_argument("--layers",     type=int, nargs="+", default=None)
    p.add_argument("--conditions", type=str, nargs="+", default=["base","b0","ft"])
    p.add_argument("--datasets",   type=str, nargs="+", default=None)
    p.add_argument("--out_dir",    type=str, default=None)
    args = p.parse_args()

    device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    family, domain = args.family, args.domain
    layers     = args.layers     if args.layers     else LAYERS[(family, domain)]
    conditions = args.conditions
    datasets   = args.datasets   if args.datasets   else DATASETS[domain]

    out_dir = args.out_dir or f"./results/{domain}"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{family}_steering_probe.json")

    log("=" * 70)
    log(f"STEERING (probe readout) — {family.upper()} {domain}")
    log(f"Device     : {device}")
    log(f"Layers     : {layers}")
    log(f"Conditions : {conditions}")
    log(f"Datasets   : {datasets}")
    log(f"K values   : {K_VALS}")
    log("=" * 70)

    results = {
        "metadata": {
            "family": family, "domain": domain,
            "layers": layers, "conditions": conditions, "datasets": datasets,
            "k_values": K_VALS,
            "protocol": "sufficiency_via_probe_readout",
            "completed_at": ts(),
        },
        "results": {},
    }

    for layer in layers:
        log(f"\n========= Layer {layer} =========")
        results["results"][str(layer)] = {}

        # ---- train probe on (probe-train data) ----
        X_tr, y_tr = load_probe_train(family, domain, layer)
        log(f"  Training probe on {len(X_tr)} samples ...")
        probe = train_probe(X_tr, y_tr)

        # ---- load all OOD activations for this layer ----
        ood = {}
        for ds in datasets:
            X, y = load_ood(family, domain, ds, layer)
            if X is None:
                log(f"  ✗ Missing OOD activations for {ds}")
                continue
            ood[ds] = (X, y)
            log(f"  {ds}: {len(X)} samples ({int((y==1).sum())} pos / {int((y==0).sum())} neg)")

        for cond in conditions:
            log(f"\n[L{layer} | {cond}] loading SAE ...")
            try:
                ckpt = resolve_ckpt(family, domain, layer, cond)
                sae  = load_sae(family, layer, ckpt).to(device).eval()
            except Exception as e:
                log(f"  ✗ Failed to load SAE: {e}")
                continue

            W_dec = sae.W_dec.detach().to("cpu").float()       # (d_sae, d_model)
            results["results"][str(layer)][cond] = {"datasets": {}}

            for ds, (X, y) in ood.items():
                t0 = time.time()
                z = encode_full(sae, X, device=device)         # (N, d_sae)
                top_pos, top_neg, z_mean_pos, z_mean_neg = select_top_features(z, y, k_max=50)
                cell = evaluate_steering(
                    X, y, z, probe, W_dec,
                    top_pos, top_neg, z_mean_pos, z_mean_neg,
                    k_values=K_VALS,
                )
                cell["feature_indices"] = {"top_pos": top_pos, "top_neg": top_neg}
                cell["z_target_mean"] = {
                    "on_top_pos": z_mean_pos[top_pos].tolist(),
                    "on_top_neg": z_mean_neg[top_neg].tolist(),
                }
                results["results"][str(layer)][cond]["datasets"][ds] = cell

                # one-line summary
                fr_pos_50 = cell["direction_pos"]["k_results"]["50"]["flip_rate_tn_to_tp"]
                fr_neg_50 = cell["direction_neg"]["k_results"]["50"]["flip_rate_tp_to_tn"]
                log(f"  L{layer}/{cond}/{ds:<18}  "
                    f"flip_TN→TP@50={fr_pos_50*100:5.1f}%  "
                    f"flip_TP→TN@50={fr_neg_50*100:5.1f}%  ({time.time()-t0:.0f}s)")

            # save incrementally
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

            del sae, W_dec
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    log(f"\n✓ Steering (probe readout) complete. Output: {out_path}")


if __name__ == "__main__":
    main()
