"""
Compute dense-probe OOD AUROC for all (family, domain, layer) combinations.

A LogisticRegression is trained on raw residual-stream activations (probe_8k split)
and evaluated on each OOD dataset's cached activations — no SAE involved.
This gives the faithfulness upper bound for the gap analysis.

Cache layout (same as run_fms.py):
  data_raw/llama/{family}_probe_8k_L{layer}.pt
  data_raw/gemma/{family}_probe_8k_L{layer}.pt
  data_raw/sentiment_llama/sentiment_probe_8k_L{layer}.pt
  data_raw/sentiment_gemma/sentiment_probe_8k_L{layer}.pt
  data_raw/{llama,gemma}/{ds_name}_L{layer}.pt          (toxicity OOD)
  data_raw/sentiment_{family}/amazon_{lang}_L{layer}.pt  (sentiment OOD)

Outputs:
  results/toxicity/llama_dense_ood.json
  results/toxicity/gemma_dense_ood.json
  results/sentiment/llama_dense_ood.json
  results/sentiment/gemma_dense_ood.json

Usage:
  python -m evaluation.run_dense_ood
"""

import json, os, time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

CONFIGS = [
    {
        "family": "llama", "domain": "toxicity",
        "layers": [16, 17, 18, 19],
        "probe_dir": "data_raw/llama",
        "probe_tmpl": "llama_probe_8k_L{layer}.pt",
        "ood_dir":   "data_raw/llama",
        "datasets":  ["hatecheck_en", "hatecheck_es", "hatecheck_it",
                      "hatecheck_fr", "measuring_hate"],
        "ood_tmpl":  "{ds}_L{layer}.pt",
        "out": "results/toxicity/llama_dense_ood.json",
    },
    {
        "family": "gemma", "domain": "toxicity",
        "layers": [13, 16, 24, 25],
        "probe_dir": "data_raw/gemma",
        "probe_tmpl": "gemma_probe_8k_L{layer}.pt",
        "ood_dir":   "data_raw/gemma",
        "datasets":  ["hatecheck_en", "hatecheck_es", "hatecheck_it",
                      "hatecheck_fr", "measuring_hate"],
        "ood_tmpl":  "{ds}_L{layer}.pt",
        "out": "results/toxicity/gemma_dense_ood.json",
    },
    {
        "family": "llama", "domain": "sentiment",
        "layers": [16, 17, 18, 19],
        "probe_dir": "data_raw/sentiment_llama",
        "probe_tmpl": "sentiment_probe_8k_L{layer}.pt",
        "ood_dir":   "data_raw/sentiment_llama",
        "datasets":  ["amazon_en", "amazon_de", "amazon_es",
                      "amazon_fr", "amazon_ja"],
        "ood_tmpl":  "amazon_{lang}_L{layer}.pt",
        "out": "results/sentiment/llama_dense_ood.json",
    },
    {
        "family": "gemma", "domain": "sentiment",
        "layers": [22, 23, 24, 25],
        "probe_dir": "data_raw/sentiment_gemma",
        "probe_tmpl": "sentiment_probe_8k_L{layer}.pt",
        "ood_dir":   "data_raw/sentiment_gemma",
        "datasets":  ["amazon_en", "amazon_de", "amazon_es",
                      "amazon_fr", "amazon_ja"],
        "ood_tmpl":  "amazon_{lang}_L{layer}.pt",
        "out": "results/sentiment/gemma_dense_ood.json",
    },
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ts():
    return time.strftime("%H:%M:%S")


def load_pt(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    acts   = d["activations"].float().numpy()
    labels = d["labels"].long().numpy()
    return acts, labels


def ood_path(cfg, ds, layer):
    tmpl = cfg["ood_tmpl"]
    if "{lang}" in tmpl:
        lang = ds.split("_")[1]   # amazon_de → de
        fname = tmpl.format(lang=lang, layer=layer)
    else:
        fname = tmpl.format(ds=ds, layer=layer)
    return os.path.join(cfg["ood_dir"], fname)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_one(cfg):
    out_path = cfg["out"]
    if os.path.exists(out_path):
        with open(out_path) as f:
            output = json.load(f)
        print(f"[{ts()}] Resuming {cfg['family']} {cfg['domain']} from {out_path}")
    else:
        output = {
            "metadata": {
                "family": cfg["family"], "domain": cfg["domain"],
                "method": "dense_logistic_probe",
                "train_split": "probe_8k",
            },
            "results": {},
        }

    for layer in cfg["layers"]:
        layer_key = str(layer)
        if layer_key in output["results"]:
            print(f"[{ts()}] L{layer} — already done, skipping")
            continue

        # Load probe_8k training activations
        probe_file = os.path.join(cfg["probe_dir"],
                                  cfg["probe_tmpl"].format(layer=layer))
        X_probe, Y_probe = load_pt(probe_file)
        print(f"[{ts()}] L{layer} — training dense probe on {len(X_probe)} samples ...")

        # Gemma's high-dimensional residual stream (2304d) needs per-sample L2
        # normalisation for lbfgs to converge.  Unlike StandardScaler, Normalizer
        # requires no training-set statistics, so there is zero covariate shift
        # when it is applied to OOD data with a different mean/variance.
        if cfg["family"] == "gemma":
            probe = Pipeline([
                ("norm", Normalizer(norm="l2")),
                ("clf",  LogisticRegression(max_iter=5000, solver="lbfgs", C=1.0)),
            ])
        else:
            probe = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)
        probe.fit(X_probe, Y_probe.astype(int))

        layer_results = {}
        for ds in cfg["datasets"]:
            path = ood_path(cfg, ds, layer)
            if not os.path.exists(path):
                print(f"  {ds}: missing {path} — skip")
                continue
            X_ood, Y_ood = load_pt(path)
            probs = probe.predict_proba(X_ood)[:, 1]
            auroc = float(roc_auc_score(Y_ood.astype(int), probs))
            layer_results[ds] = {"auroc": auroc, "n_samples": len(Y_ood)}
            print(f"  {ds}: AUROC={auroc:.4f}  (n={len(Y_ood)})")

        output["results"][layer_key] = layer_results
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"[{ts()}] saved → {out_path}")


def main():
    for cfg in CONFIGS:
        os.makedirs(os.path.dirname(cfg["out"]), exist_ok=True)
        print(f"\n[{ts()}] === {cfg['family'].upper()} × {cfg['domain'].upper()} ===")
        run_one(cfg)
    print(f"\n[{ts()}] All done.")


if __name__ == "__main__":
    main()
