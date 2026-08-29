"""
Reconstruction metrics (R^2, L_0) on the OOD datasets, for every condition.

Why this script exists
----------------------
The main OOD tables report, per layer, the mean OOD AUROC together with the
reconstruction fidelity (R^2) and sparsity (L_0) of the SAE on the same OOD
data. Those numbers exist for base / b0 / ft in `results/{domain}/{family}_ood.json`,
but the G-SAE condition was added later (for the rebuttal) through
`run_linear_probes.py`, which only records AUROC. This script fills the gap so
that G-SAE can be reported as a full condition in the main tables.

Definitions match `evaluation/ood_eval.py::compute_sae_metrics` exactly:

    L0  = mean number of strictly positive latents per sample
    MSE = mean squared reconstruction error per element
    R^2 = 1 - MSE / Var(X), with Var the global scalar variance of the
          activation matrix (verified to reproduce the published per-dataset
          r2/l0/mse values to five decimals)

Values are computed per OOD dataset and then aggregated (mean, std) over
datasets, which is what the tables display.

Run `--conditions base b0 ft gsae` to reproduce the published columns as a
correctness check before trusting the new gsae ones.

Usage
-----
    python -m evaluation.run_recon_metrics --family gemma --domain toxicity
    python -m evaluation.run_recon_metrics --all --conditions gsae
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from probesae.models.load_sae import load_sae
from evaluation.run_fms import (
    FAMILY_LAYERS,
    DOMAIN_DATASETS,
    get_ckpt_path,
)
from evaluation.run_linear_probes import load_pt, ood_file

OUT_TMPL = "results/{domain}/{family}_recon_metrics.json"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@torch.no_grad()
def recon_metrics(sae, X_np, device, batch_size=512):
    """L0 and R^2 for one activation matrix, batched to bound memory."""
    X = torch.from_numpy(X_np).float()
    n_active_sum, n_rows, n_elems = 0.0, 0, 0
    sq_err = 0.0
    var = X.var().item()          # global scalar variance, as in the published pipeline

    for i in range(0, len(X), batch_size):
        xb = X[i:i + batch_size].to(device)
        z = sae.encode(xb)
        xhat = sae.decode(z)
        n_active_sum += (z > 0).float().sum(dim=-1).sum().item()
        n_rows += xb.shape[0]
        n_elems += xb.numel()
        sq_err += ((xb - xhat) ** 2).sum().item()

    l0 = n_active_sum / max(n_rows, 1)
    mse = sq_err / max(n_elems, 1)
    r2 = 1.0 - mse / var if var > 0 else float("nan")
    return l0, r2, mse


def evaluate_cell(family, domain, conditions, device):
    layers = FAMILY_LAYERS[(family, domain)]
    datasets = DOMAIN_DATASETS[domain]
    out = {}

    for layer in layers:
        log(f"=== {family}/{domain}/L{layer} ===")
        ood = []
        for ds in datasets:
            path = ood_file(family, domain, ds, layer)
            if not os.path.exists(path):
                log(f"  missing {path} — skipped")
                continue
            X, _ = load_pt(path)
            ood.append((ds, X))

        layer_res = {}
        for cond in conditions:
            ckpt = get_ckpt_path(family, domain, layer, cond)
            if not os.path.exists(ckpt):
                log(f"  {cond}: checkpoint not found ({ckpt}) — skipped")
                continue
            sae = load_sae(family, layer, ckpt).to(device).eval()

            per_ds = {}
            for name, X in ood:
                l0, r2, mse = recon_metrics(sae, X, device)
                per_ds[name] = {"l0": l0, "r2": r2, "mse": mse}

            l0s = [v["l0"] for v in per_ds.values()]
            r2s = [v["r2"] for v in per_ds.values()]
            layer_res[cond] = {
                "l0_mean": float(np.mean(l0s)), "l0_std": float(np.std(l0s)),
                "r2_mean": float(np.mean(r2s)), "r2_std": float(np.std(r2s)),
                "per_dataset": per_ds,
            }
            log(f"  {cond:>5}: R2={np.mean(r2s):.4f} (±{np.std(r2s):.4f})  "
                f"L0={np.mean(l0s):.1f} (±{np.std(l0s):.1f})")
            del sae
            torch.cuda.empty_cache()

        out[str(layer)] = layer_res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["gemma", "llama"])
    ap.add_argument("--domain", choices=["toxicity", "sentiment"])
    ap.add_argument("--all", action="store_true", help="run all four cells")
    ap.add_argument("--conditions", nargs="+", default=["gsae"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cells = ([("gemma", "toxicity"), ("llama", "toxicity"),
              ("gemma", "sentiment"), ("llama", "sentiment")]
             if args.all else [(args.family, args.domain)])

    for family, domain in cells:
        res = evaluate_cell(family, domain, args.conditions, args.device)
        path = OUT_TMPL.format(domain=domain, family=family)
        prior = json.load(open(path)) if os.path.exists(path) else {"results": {}}
        for L, v in res.items():
            prior["results"].setdefault(L, {}).update(v)
        prior["metadata"] = {
            "experiment": "ood_reconstruction_metrics",
            "family": family, "domain": domain,
            "definition": "L0 = mean(#z>0); MSE = mean squared error per element; R2 = 1 - MSE/Var(X)",
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(prior, open(path, "w"), indent=1)
        log(f"wrote {path}")


if __name__ == "__main__":
    main()
