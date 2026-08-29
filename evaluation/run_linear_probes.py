"""
Cross-classifier linear-probe evaluation — circularity control.

Motivation
----------
ProbeSAE is trained with a logistic-regression-style linear head
(BCE on w·z + b), and the concept faithfulness gap is reported with a
logistic-regression sparse probe. A reviewer may object that the gap closure
is an artifact of matching the training and evaluation probe *objective*.

ProbeSAE's claim is that it makes the concept *linearly separable* in the SAE
feature space. The correct control is therefore another **linear** classifier
with a **different training objective** — not a non-linear probe (which tests
the unrelated hypothesis of non-linear extractability). If the features are
genuinely linearly separable, a max-margin (SVM) and a squared-loss (Ridge)
linear classifier should recover the same closed gap as logistic regression.

For every (family, domain, layer, condition) we report OOD AUROC under three
linear probes with distinct objectives:

    lr     LogisticRegression   (maximum-likelihood / cross-entropy)
    svm    LinearSVC            (hinge / max-margin)
    ridge  RidgeClassifier      (squared error on ±1 labels)

The gap is computed against a same-probe dense ceiling:

    gap(probe, cond) = AUROC_dense(probe) − AUROC_sparse(probe, cond)

All three are deterministic, so there is no seed variance. No SAE training is
performed: all 16 cells reuse existing checkpoints and pre-extracted
activations under data_raw/.

Usage
-----
    python -m evaluation.run_linear_probes --family gemma --domain toxicity
    python -m evaluation.run_linear_probes --all --gpu 0
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import roc_auc_score

from sklearn.preprocessing import Normalizer
from sklearn.pipeline import Pipeline

from probesae.models.load_sae import load_sae
from evaluation.run_fms import (
    FAMILY_LAYERS,
    DOMAIN_DATASETS,
    CACHE_DIR,
    get_ckpt_path,
    encode_with_sae,
)

CONDITIONS = ["base", "b0", "ft"]   # default; override with --conditions
PROBES = ["lr", "svm", "ridge"]
SEED = 42


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_pt(path):
    """Load a cached activation file in full (no balancing) — matches the paper."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    X = d["activations"].float().numpy()
    y = d["labels"].long().numpy()
    return X, y


def load_probe_split(family, domain, layer):
    """In-distribution probe_8k split used to train every probe."""
    if domain == "toxicity":
        path = os.path.join(CACHE_DIR[(family, domain)],
                            f"{family}_probe_8k_L{layer}.pt")
    else:
        path = os.path.join(CACHE_DIR[(family, domain)],
                            f"sentiment_probe_8k_L{layer}.pt")
    return load_pt(path)


def ood_file(family, domain, ds_name, layer):
    root = CACHE_DIR[(family, domain)]
    if domain == "sentiment":
        lang = ds_name.split("_")[1]
        return os.path.join(root, f"amazon_{lang}_L{layer}.pt")
    return os.path.join(root, f"{ds_name}_L{layer}.pt")


def make_probe(kind, side, family):
    """
    Build a linear probe. Preprocessing reproduces the paper's pipeline:
      - dense side, Gemma: per-sample L2 Normalizer (stateless → no OOD covariate
        shift) so lbfgs/liblinear converge on the 2304-d residual stream.
      - sparse side: raw SAE features (the paper does not normalise these).
    The classifier objective is what varies across probes:
      lr=cross-entropy, svm=squared-hinge (max-margin), ridge=squared-error.
    """
    if kind == "lr":
        if side == "dense":
            clf = LogisticRegression(solver="lbfgs",
                                     max_iter=5000 if family == "gemma" else 1000,
                                     C=1.0)
        else:  # sparse — matches eval_utils.train_probe used for the paper's gap
            clf = LogisticRegression(solver="liblinear", max_iter=200,
                                     C=1.0, random_state=SEED)
    elif kind == "svm":
        clf = LinearSVC(C=1.0, loss="squared_hinge", dual=True,
                        max_iter=2000, random_state=SEED)
    elif kind == "ridge":
        clf = RidgeClassifier(alpha=1.0, solver="lsqr")
    else:
        raise ValueError(kind)

    if side == "dense" and family == "gemma":
        return Pipeline([("norm", Normalizer(norm="l2")), ("clf", clf)])
    return clf


def probe_scores(clf, X):
    """Continuous scores for AUROC (probability for LR, margin for SVM/Ridge)."""
    est = clf.named_steps["clf"] if isinstance(clf, Pipeline) else clf
    if hasattr(est, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)


def train_eval(kind, side, family, X_tr, y_tr, ood):
    """
    Train a linear probe; return (mean OOD AUROC, {dataset: AUROC}).
    `ood` is a list of (name, X, y).
    """
    clf = make_probe(kind, side, family)
    clf.fit(X_tr, y_tr)
    per_ds = {}
    for name, Xo, yo in ood:
        yo = np.asarray(yo).astype(int)
        if len(set(yo.tolist())) < 2:
            continue
        s = probe_scores(clf, Xo)
        per_ds[name] = float(roc_auc_score(yo, s))
    mean = float(np.mean(list(per_ds.values()))) if per_ds else None
    return mean, per_ds


def evaluate_cell(family, domain, device, conditions, existing=None):
    layers = FAMILY_LAYERS[(family, domain)]
    datasets = DOMAIN_DATASETS[domain]
    existing = existing or {}
    out = {}

    for layer in layers:
        log(f"\n=== {family} / {domain} / L{layer} ===")
        X_probe, y_probe = load_probe_split(family, domain, layer)

        # Full OOD residual activations (no balancing) — shared across conditions.
        ood_resid = []   # list of (name, X, y)
        for ds in datasets:
            path = ood_file(family, domain, ds, layer)
            if not os.path.exists(path):
                log(f"  missing OOD {path} — skip")
                continue
            X, y = load_pt(path)
            ood_resid.append((ds, X, y))

        prior = existing.get(str(layer), {})

        # ---- Dense ceiling per probe: mean + per-dataset ----
        if prior.get("dense") and prior.get("dense_per_dataset"):
            dense = prior["dense"]
            dense_pd = prior["dense_per_dataset"]
            log("  dense ceiling: reused from existing results")
        else:
            dense, dense_pd = {}, {}
            for kind in PROBES:
                dense[kind], dense_pd[kind] = train_eval(
                    kind, "dense", family, X_probe, y_probe, ood_resid)
            log("  dense ceiling: " +
                "  ".join(f"{k}={dense[k]:.4f}" for k in PROBES))

        # Start from prior conditions so we only add/update the requested ones.
        layer_res = {"dense": dense, "dense_per_dataset": dense_pd,
                     "conditions": dict(prior.get("conditions", {}))}

        # ---- Sparse probes per condition (raw features as CSR) ----
        for cond in conditions:
            ckpt = get_ckpt_path(family, domain, layer, cond)
            sae = load_sae(family, layer, ckpt).to(device).eval()

            z_probe = csr_matrix(encode_with_sae(sae, X_probe, device))
            ood_sparse = [(name, csr_matrix(encode_with_sae(sae, Xo, device)), yo)
                          for name, Xo, yo in ood_resid]

            cond_res = {}
            for kind in PROBES:
                sparse, sparse_pd = train_eval(
                    kind, "sparse", family, z_probe, y_probe, ood_sparse)
                gap = (dense[kind] - sparse
                       if (dense[kind] is not None and sparse is not None) else None)
                gap_pd = {ds: dense_pd[kind][ds] - sparse_pd[ds]
                          for ds in sparse_pd if ds in dense_pd[kind]}
                cond_res[kind] = {"sparse_auroc": sparse, "gap": gap,
                                  "sparse_per_dataset": sparse_pd,
                                  "gap_per_dataset": gap_pd}
            layer_res["conditions"][cond] = cond_res
            log(f"  {cond:>4}: " + "  ".join(
                f"{k}(spars={cond_res[k]['sparse_auroc']:.4f},gap={cond_res[k]['gap']:+.4f})"
                for k in PROBES))

            del sae, z_probe, ood_sparse
            torch.cuda.empty_cache()

        out[str(layer)] = layer_res

    return out


def main():
    p = argparse.ArgumentParser(description="Cross-classifier linear-probe circularity control.")
    p.add_argument("--family", choices=["gemma", "llama"])
    p.add_argument("--domain", choices=["toxicity", "sentiment"])
    p.add_argument("--all", action="store_true", help="Run all 4 family×domain cells.")
    p.add_argument("--conditions", nargs="+", default=CONDITIONS,
                   help="Conditions to (re)compute; merged into existing results.")
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    log(f"Device: {device}  conditions: {args.conditions}")

    if args.all:
        cells = list(FAMILY_LAYERS.keys())
    else:
        if not (args.family and args.domain):
            p.error("specify --family and --domain, or --all")
        cells = [(args.family, args.domain)]

    for family, domain in cells:
        out_path = f"results/{domain}/{family}_linear_probes.json"
        existing = {}
        if os.path.exists(out_path):
            with open(out_path) as f:
                existing = json.load(f).get("results", {})
        res = evaluate_cell(family, domain, device, args.conditions, existing)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        meta = {
            "experiment": "linear_probe_circularity_control",
            "family": family,
            "domain": domain,
            "probes": {
                "lr": "LogisticRegression (cross-entropy / MLE)",
                "svm": "LinearSVC (squared-hinge / max-margin)",
                "ridge": "RidgeClassifier (squared error on ±1)",
            },
            "note": ("gap = dense_auroc - sparse_auroc, mean over OOD datasets; "
                     "dense ceiling uses the same linear probe family. All probes "
                     "are deterministic."),
        }
        with open(out_path, "w") as f:
            json.dump({"metadata": meta, "results": res}, f, indent=2)
        log(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
