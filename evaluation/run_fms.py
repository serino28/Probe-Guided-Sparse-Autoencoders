"""
Compute FMS (Fidelity Measurement Score) for Base / β=0 / ProbeSAE conditions.

Implements the metric from:
  "Measuring and Guiding Monosemanticity" (NeurIPS 2025)
  https://github.com/ml-research/measuring-and-guiding-monosemanticity

FMS pipeline per feature f:
  1. Load pre-cached residual-stream activations → encode through SAE → latents
  2. Train a decision stump on feature f alone → Accuracy_f
  3. MS_global = 1 - mean(Acc_deeper - Acc_stump)
  4. MS_local  = 2 * (Acc_stump - Acc_ablated)
  5. FMS_f     = Acc_f * (MS_local + MS_global) / 2

Uses pre-extracted residual-stream activations from data_raw/ — no LLM inference needed.

Cache layout:
  data_raw/llama/{ds_name}_L{layer}.pt          (toxicity, LLaMA)
  data_raw/gemma/{ds_name}_L{layer}.pt          (toxicity, Gemma)
  data_raw/sentiment_llama/amazon_{lang}_L{layer}.pt  (sentiment, LLaMA)
  data_raw/sentiment_gemma/amazon_{lang}_L{layer}.pt  (sentiment, Gemma)

Each .pt file: {"activations": Tensor[N, d_model], "labels": Tensor[N]}

Outputs:
  results/{domain}/{family}_fms.json

Usage:
  python -m evaluation.run_fms --family llama --domain toxicity
  python -m evaluation.run_fms --family llama --domain sentiment
  python -m evaluation.run_fms --family gemma --domain toxicity
  python -m evaluation.run_fms --family gemma --domain sentiment
"""

import argparse, json, os, time
import numpy as np
import torch
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import balanced_accuracy_score

from probesae.models.load_sae import load_sae

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

FAMILY_LAYERS = {
    ("llama", "toxicity"):  [16, 17, 18, 19],
    ("llama", "sentiment"): [16, 17, 18, 19],
    ("gemma", "toxicity"):  [13, 16, 24, 25],
    ("gemma", "sentiment"): [22, 23, 24, 25],
}

# Datasets per domain: name → cache key used in filename
DOMAIN_DATASETS = {
    "toxicity":  ["hatecheck_en", "hatecheck_es", "hatecheck_it",
                  "hatecheck_fr", "measuring_hate"],
    "sentiment": ["amazon_en", "amazon_de", "amazon_es",
                  "amazon_fr", "amazon_ja"],
}

# Cache root dirs per (family, domain)
CACHE_DIR = {
    ("llama", "toxicity"):  "data_raw/llama",
    ("gemma", "toxicity"):  "data_raw/gemma",
    ("llama", "sentiment"): "data_raw/sentiment_llama",
    ("gemma", "sentiment"): "data_raw/sentiment_gemma",
}


def get_ckpt_path(family, domain, layer, cond):
    """Resolve checkpoint path for any (family, domain, layer, cond) combination."""
    model_dir = f"models/{domain}/{family}"

    if cond == "base":
        if family == "llama":
            return f"sae_checkpoints/llama_8b_L{layer}_LXR/sae.pt"
        else:
            return f"sae_checkpoints/gemma_2b_L{layer}/sae.pt"

    if cond == "b0":
        if family == "llama" and domain == "toxicity":
            return f"{model_dir}/llama_L{layer}_B0.0_N100000.pt"
        if family == "llama" and domain == "sentiment":
            return f"{model_dir}/llama_L{layer}_B0.0_N100000_E3.pt"
        return f"{model_dir}/{family}_L{layer}_B0.0_N100000_E5.pt"

    if cond == "gsae":
        return f"{model_dir}/{family}_L{layer}_GSAE.pt"

    # ft: ProbeSAE selected checkpoint
    if family == "gemma" and domain == "toxicity":
        return f"{model_dir}/gemma_L{layer}_B1.0_N100000.pt"

    sel_candidates = [
        f"results/{domain}/selected_configs_{family}.json",
        f"results/{domain}/selected_configs_{family}_sentiment.json",
    ]
    sel_path = next((p for p in sel_candidates if os.path.exists(p)), None)
    if sel_path is None:
        raise FileNotFoundError(f"No selected_configs found for {family}/{domain}")
    with open(sel_path) as f:
        sel = json.load(f)
    cfg  = sel[str(layer)]
    beta = cfg["beta_class"]
    n    = int(cfg["train_samples"])
    e    = int(cfg["epochs"])
    return f"{model_dir}/{family}_L{layer}_B{beta:.1f}_N{n}_E{e}.pt"


# ---------------------------------------------------------------------------
# Cached activation loading
# ---------------------------------------------------------------------------

def cache_filename(family, domain, ds_name, layer):
    """Return path to pre-cached residual-stream activations."""
    root = CACHE_DIR[(family, domain)]
    if domain == "sentiment":
        lang = ds_name.split("_")[1]          # amazon_de → de
        fname = f"amazon_{lang}_L{layer}.pt"
    else:
        fname = f"{ds_name}_L{layer}.pt"      # hatecheck_en_L16.pt
    return os.path.join(root, fname)


def load_cached_acts(family, domain, ds_name, layer, max_per_class=1000):
    """
    Load pre-cached activations for one dataset/layer.
    Returns (acts: np.ndarray [N, d_model], labels: np.ndarray [N]).
    Balances to min(minority_class, max_per_class) per class.
    """
    path = cache_filename(family, domain, ds_name, layer)
    data = torch.load(path, map_location="cpu", weights_only=True)
    acts   = data["activations"].float().numpy()   # [N, d_model]
    labels = data["labels"].long().numpy()          # [N]

    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    n = min(len(pos_idx), len(neg_idx), max_per_class)

    rng = np.random.default_rng(42)
    pos_sel = rng.choice(pos_idx, n, replace=False)
    neg_sel = rng.choice(neg_idx, n, replace=False)
    idx = np.concatenate([pos_sel, neg_sel])
    rng.shuffle(idx)
    return acts[idx], labels[idx]


def build_pool(family, domain, layer, max_per_class=1000):
    """
    Load, balance, and concatenate activations from all domain datasets.
    Returns (pool_acts [N, d_model], pool_labels [N]).
    """
    all_acts, all_labels = [], []
    for ds_name in DOMAIN_DATASETS[domain]:
        a, l = load_cached_acts(family, domain, ds_name, layer, max_per_class)
        all_acts.append(a)
        all_labels.append(l)
        print(f"  {ds_name}: {len(l)} samples "
              f"(pos={(l==1).sum()}, neg={(l==0).sum()})")

    acts   = np.concatenate(all_acts,   axis=0)
    labels = np.concatenate(all_labels, axis=0)

    # Re-balance full pool
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    n = min(len(pos_idx), len(neg_idx))
    rng = np.random.default_rng(42)
    pos_sel = rng.choice(pos_idx, n, replace=False)
    neg_sel = rng.choice(neg_idx, n, replace=False)
    idx = np.concatenate([pos_sel, neg_sel])
    rng.shuffle(idx)

    pool_acts   = acts[idx]
    pool_labels = labels[idx]
    print(f"  → pooled total: {len(pool_labels)} samples "
          f"(pos={(pool_labels==1).sum()}, neg={(pool_labels==0).sum()})")
    return pool_acts, pool_labels


# ---------------------------------------------------------------------------
# SAE encoding
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_with_sae(sae, resid_acts: np.ndarray, device, batch_size=512):
    """
    Pass residual-stream activations through SAE encoder.
    resid_acts: np.ndarray [N, d_model]
    Returns: np.ndarray [N, d_sae]
    """
    sae = sae.to(device)
    X   = torch.from_numpy(resid_acts).float()
    out = []
    for i in range(0, len(X), batch_size):
        x = X[i:i + batch_size].to(device)
        if hasattr(sae, "encode"):
            latents = sae.encode(x)
        else:
            latents = sae(x).feature_acts
        out.append(latents.cpu().float())
    return torch.cat(out, dim=0).numpy()   # [N, d_sae]


# ---------------------------------------------------------------------------
# FMS computation
# ---------------------------------------------------------------------------

def compute_fms(feature_acts: np.ndarray, labels: np.ndarray,
                n_iterations: int = 10, test_size: float = 0.3,
                random_state: int = 42):
    """
    Paper-exact FMS from 'Measuring and Guiding Monosemanticity' (NeurIPS 2025).
    Single 70/30 stratified split; no CV.
    """
    from sklearn.model_selection import train_test_split

    labels = np.array(labels)
    acts   = feature_acts.copy()

    X_tr, X_te, y_tr, y_te = train_test_split(
        acts, labels, test_size=test_size,
        random_state=random_state, stratify=labels,
    )

    results = []

    for i in range(n_iterations):
        # 1. Full DT → root feature
        clf_full = DecisionTreeClassifier(
            criterion="gini", max_depth=None,
            class_weight="balanced", random_state=random_state,
        )
        clf_full.fit(X_tr, y_tr)
        f = int(clf_full.tree_.feature[0])

        x_f_tr = X_tr[:, f].reshape(-1, 1)
        x_f_te = X_te[:, f].reshape(-1, 1)

        # 2. Stump on f
        clf_stump = DecisionTreeClassifier(
            criterion="gini", max_depth=1,
            class_weight="balanced", random_state=random_state,
        )
        clf_stump.fit(x_f_tr, y_tr)
        acc_stump = balanced_accuracy_score(y_te, clf_stump.predict(x_f_te))

        # 3. Deeper trees on f → MS_global
        acc_deeper = []
        for depth in (2, 3):
            clf_d = DecisionTreeClassifier(
                criterion="gini", max_depth=depth,
                class_weight="balanced", random_state=random_state,
            )
            clf_d.fit(x_f_tr, y_tr)
            acc_deeper.append(balanced_accuracy_score(y_te, clf_d.predict(x_f_te)))

        ms_global = float(np.clip(
            1.0 - np.mean([a - acc_stump for a in acc_deeper]), 0.0, 1.0
        ))

        # 4. Zero f → MS_local
        X_tr_ab = X_tr.copy(); X_tr_ab[:, f] = 0.0
        X_te_ab = X_te.copy(); X_te_ab[:, f] = 0.0
        clf_ab = DecisionTreeClassifier(
            criterion="gini", max_depth=3,
            class_weight="balanced", random_state=random_state,
        )
        clf_ab.fit(X_tr_ab, y_tr)
        acc_ablated = balanced_accuracy_score(y_te, clf_ab.predict(X_te_ab))
        ms_local = float(np.clip(2.0 * (acc_stump - acc_ablated), 0.0, 1.0))

        fms = float(acc_stump * (ms_local + ms_global) / 2.0)

        results.append({
            "iteration":   i,
            "feature_idx": f,
            "accuracy":    float(acc_stump),
            "ms_local":    ms_local,
            "ms_global":   ms_global,
            "fms":         fms,
        })

        # Zero f permanently for next iteration
        X_tr[:, f] = 0.0
        X_te[:, f] = 0.0

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def ts():
    return time.strftime("%H:%M:%S")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family",     required=True, choices=["llama", "gemma"])
    parser.add_argument("--domain",     required=True, choices=["toxicity", "sentiment"])
    parser.add_argument("--layers",     type=int, nargs="+", default=None)
    parser.add_argument("--conditions", type=str, nargs="+",
                        default=["base", "b0", "ft"])
    parser.add_argument("--n_iterations",  type=int, default=10)
    parser.add_argument("--max_per_class", type=int, default=1000,
                        help="Max samples per class per dataset before pooling")
    parser.add_argument("--gpu_id",        type=int, default=0)
    parser.add_argument("--batch_size",    type=int, default=512,
                        help="SAE encoding batch size (no LLM needed, so can be large)")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    layers = args.layers or FAMILY_LAYERS[(args.family, args.domain)]

    out_path = f"results/{args.domain}/{args.family}_fms.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if os.path.exists(out_path):
        with open(out_path) as f:
            output = json.load(f)
        print(f"[{ts()}] Resuming from {out_path}")
    else:
        output = {"metadata": {
            "family":        args.family,
            "domain":        args.domain,
            "n_iterations":  args.n_iterations,
            "max_per_class": args.max_per_class,
            "pooling":       "last_token_cached",
            "balancing":     "per_dataset_capped_then_pooled",
            "method":        "FMS_NeurIPS2025",
        }, "results": {}}

    for layer in layers:
        layer_key = str(layer)
        if layer_key not in output["results"]:
            output["results"][layer_key] = {}

        # Build pooled activation matrix for this layer (cached, no LLM)
        print(f"\n[{ts()}] Building pool for L{layer} ...")
        pool_acts, pool_labels = build_pool(
            args.family, args.domain, layer, args.max_per_class
        )

        for cond in args.conditions:
            if cond in output["results"][layer_key]:
                print(f"[{ts()}] L{layer}/{cond} — already done, skipping")
                continue

            try:
                ckpt_path = get_ckpt_path(args.family, args.domain, layer, cond)
                print(f"[{ts()}] L{layer}/{cond} — loading SAE from {ckpt_path}")
                sae = load_sae(args.family, layer, ckpt_path)
                sae.eval()
            except Exception as e:
                print(f"  [ERROR] could not load SAE: {e}")
                continue

            t0 = time.time()
            try:
                print(f"  [{ts()}] encoding {len(pool_acts)} samples through SAE ...")
                latents = encode_with_sae(sae, pool_acts, device, args.batch_size)

                print(f"  [{ts()}] computing FMS (n_iter={args.n_iterations}) ...")
                fms_results = compute_fms(
                    latents, pool_labels,
                    n_iterations=args.n_iterations,
                )

                fms_vals = [r["fms"]      for r in fms_results]
                acc_vals = [r["accuracy"] for r in fms_results]
                cond_result = {
                    "fms_mean":   float(np.mean(fms_vals)),
                    "fms_std":    float(np.std(fms_vals)),
                    "fms_max":    float(np.max(fms_vals)),
                    "acc_mean":   float(np.mean(acc_vals)),
                    "n_samples":  int(len(pool_labels)),
                    "iterations": fms_results,
                }
                print(f"  [{ts()}] FMS mean={cond_result['fms_mean']:.3f}  "
                      f"max={cond_result['fms_max']:.3f}  ({time.time()-t0:.1f}s)")

            except Exception as e:
                print(f"  [ERROR] {e}")
                import traceback; traceback.print_exc()
                cond_result = {"error": str(e)}

            output["results"][layer_key][cond] = cond_result
            with open(out_path, "w") as f:
                json.dump(output, f, indent=2)
            print(f"  [{ts()}] saved → {out_path}")

            sae.cpu()
            torch.cuda.empty_cache()

    print(f"\n[{ts()}] Done. Results in {out_path}")


if __name__ == "__main__":
    main()
