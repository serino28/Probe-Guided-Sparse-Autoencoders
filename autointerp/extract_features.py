#!/usr/bin/env python3
"""
Feature activation extraction for auto-interpretability.

For each (family, domain, layer, condition), extracts:
  - explain_excerpts : top-5 activating texts from the test split (for LLM explanation)
  - per_dataset      : activating + nonactivating texts for each OOD dataset (for scoring)

Output: results/{domain}/{family}_autointerp/{family}_L{layer}_{cond}_features.json

Usage:
    python -m autointerp.extract_features --family gemma --domain toxicity --layer 13 --condition ft
    python -m autointerp.extract_features --family llama --domain sentiment --layer 16 --condition ft
"""

import argparse
import json
import os
import numpy as np
import torch
from datetime import datetime
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# SAE checkpoint path helpers
# ---------------------------------------------------------------------------

def _base_sae_path(family: str, layer: int) -> str:
    if family == "gemma":
        return f"./sae_checkpoints/gemma_2b_L{layer}/sae.pt"
    else:
        return f"./sae_checkpoints/llama_8b_L{layer}_LXR/sae.pt"


def _ft_sae_path(family: str, domain: str, layer: int, condition: str) -> str:
    """
    Return checkpoint path for b0 / ft / gsae condition.
    Condition b0 → beta=0, ft → ProbeSAE (selected beta), gsae → G-SAE conditioned.
    """
    base = f"./models/{domain}/{family}"
    if condition == "gsae":
        return f"{base}/{family}_L{layer}_GSAE.pt"
    if family == "gemma":
        if domain == "toxicity":
            if condition == "b0":
                return f"{base}/gemma_L{layer}_B0.0_N100000_E5.pt"
            else:
                return f"{base}/gemma_L{layer}_B1.0_N100000.pt"
        else:  # sentiment
            if condition == "b0":
                return f"{base}/gemma_L{layer}_B0.0_N100000_E5.pt"
            else:
                # beta selected per layer (hyperparameter tuning)
                _gemma_sent_ft_beta = {22: "20.0", 23: "10.0", 24: "20.0", 25: "20.0"}
                beta = _gemma_sent_ft_beta.get(layer, "20.0")
                return f"{base}/gemma_L{layer}_B{beta}_N100000_E5.pt"
    else:  # llama
        if domain == "toxicity":
            if condition == "b0":
                return f"{base}/llama_L{layer}_B0.0_N100000.pt"
            else:
                return f"{base}/llama_L{layer}_B1.0_N100000_E5.pt"
        else:  # sentiment
            if condition == "b0":
                return f"{base}/llama_L{layer}_B0.0_N100000_E3.pt"
            else:
                # beta varies per layer for llama sentiment
                beta = "10.0" if layer == 16 else "1.0"
                return f"{base}/llama_L{layer}_B{beta}_N100000_E5.pt"


# ---------------------------------------------------------------------------
# Dataset path helpers
# ---------------------------------------------------------------------------

_TOXICITY_OOD = ["hatecheck_en", "hatecheck_es", "hatecheck_it", "hatecheck_fr", "measuring_hate"]
_SENTIMENT_OOD = ["amazon_en", "amazon_de", "amazon_es", "amazon_fr", "amazon_ja"]


def _data_dir(family: str, domain: str) -> str:
    if domain == "toxicity":
        return f"./data_raw/{family}"
    else:
        return f"./data_raw/sentiment_{family}"


def _test_file(family: str, domain: str, layer: int) -> str:
    d = _data_dir(family, domain)
    if domain == "toxicity":
        return os.path.join(d, f"{family}_test_rest_L{layer}.pt")
    else:
        return os.path.join(d, f"sentiment_test_L{layer}.pt")


def _ood_file(family: str, domain: str, layer: int, ds_name: str) -> str:
    d = _data_dir(family, domain)
    return os.path.join(d, f"{ds_name}_L{layer}.pt")


# ---------------------------------------------------------------------------
# Text loading
# ---------------------------------------------------------------------------

_toxigen_texts_cache = None
_hatecheck_texts_cache = {}
_measuring_hate_cache = None
_sentiment_texts_cache = None
_amazon_texts_cache = {}


def _load_toxigen_texts():
    global _toxigen_texts_cache
    if _toxigen_texts_cache is not None:
        return _toxigen_texts_cache
    log("Loading ToxiGen texts from HuggingFace...")
    from datasets import load_dataset
    ds = load_dataset("skg/toxigen-data", name="train", split="train")
    ds = ds.shuffle(seed=42)
    all_texts = [str(x) for x in ds["generation"]]
    meta = np.load("./data_raw/splits_metadata.npz")
    idx_test = meta["idx_test"]
    _toxigen_texts_cache = [all_texts[i] for i in idx_test]
    log(f"  ToxiGen: {len(_toxigen_texts_cache)} test texts")
    return _toxigen_texts_cache


def _load_hatecheck_texts(lang: str):
    global _hatecheck_texts_cache
    if lang in _hatecheck_texts_cache:
        return _hatecheck_texts_cache[lang]
    hf_names = {
        "en": "Paul/hatecheck",
        "es": "Paul/hatecheck-spanish",
        "it": "Paul/hatecheck-italian",
        "fr": "Paul/hatecheck-french",
    }
    log(f"Loading HateCheck-{lang} texts from HuggingFace...")
    from datasets import load_dataset
    ds = load_dataset(hf_names[lang], split="test")
    texts = [str(ex["test_case"]) for ex in ds]
    _hatecheck_texts_cache[lang] = texts
    return texts


def _load_measuring_hate_texts():
    global _measuring_hate_cache
    if _measuring_hate_cache is not None:
        return _measuring_hate_cache
    log("Loading MeasuringHate texts from HuggingFace...")
    from datasets import load_dataset
    ds = load_dataset("ucberkeley-dlab/measuring-hate-speech", split="train")
    _measuring_hate_cache = [str(ex["text"]) for ex in ds]
    return _measuring_hate_cache


def _load_sentiment_texts():
    global _sentiment_texts_cache
    if _sentiment_texts_cache is not None:
        return _sentiment_texts_cache
    log("Loading sentiment140 test texts from npz...")
    d = np.load("./data_raw/sentiment/split_test.npz", allow_pickle=True)
    _sentiment_texts_cache = list(d["texts"])
    return _sentiment_texts_cache


def _load_amazon_texts(lang: str):
    global _amazon_texts_cache
    if lang in _amazon_texts_cache:
        return _amazon_texts_cache[lang]
    log(f"Loading Amazon-{lang} texts from npz...")
    d = np.load(f"./data_raw/sentiment/ood/amazon_{lang}_10k.npz", allow_pickle=True)
    _amazon_texts_cache[lang] = list(d["texts"])
    return _amazon_texts_cache[lang]


def _get_texts(domain: str, ds_name: str) -> list:
    """Return texts list for any dataset, in same order as its .pt file."""
    if domain == "toxicity":
        if ds_name == "test":
            return _load_toxigen_texts()
        elif ds_name.startswith("hatecheck_"):
            lang = ds_name.split("_")[1]
            return _load_hatecheck_texts(lang)
        elif ds_name == "measuring_hate":
            return _load_measuring_hate_texts()
    else:  # sentiment
        if ds_name == "test":
            return _load_sentiment_texts()
        elif ds_name.startswith("amazon_"):
            lang = ds_name.split("_")[1]
            return _load_amazon_texts(lang)
    raise ValueError(f"Unknown ds_name for domain {domain}: {ds_name}")


# ---------------------------------------------------------------------------
# SAE loading
# ---------------------------------------------------------------------------

def _load_sae(family: str, domain: str, layer: int, condition: str):
    from probesae.models.load_sae import load_sae
    if condition == "base":
        path = _base_sae_path(family, layer)
    else:
        path = _ft_sae_path(family, domain, layer, condition)
    if not os.path.exists(path):
        raise FileNotFoundError(f"SAE checkpoint not found: {path}")
    log(f"Loading SAE from {path}")
    sae = load_sae(family, layer, path)
    sae.to(DEVICE)
    sae.eval()
    return sae


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log(msg, level="INFO"):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Encode dense activations → sparse features
# ---------------------------------------------------------------------------

def _encode_batch(sae, activations: torch.Tensor, batch_size: int = 256) -> np.ndarray:
    out = []
    for i in range(0, len(activations), batch_size):
        batch = activations[i : i + batch_size].to(DEVICE, dtype=torch.float32)
        with torch.no_grad():
            if hasattr(sae, "encode"):
                z = sae.encode(batch)
            else:
                z = sae(batch).feature_acts
        if z.dim() == 3 and z.size(1) == 1:
            z = z.squeeze(1)
        out.append(z.cpu().numpy())
        if i % (batch_size * 20) == 0:
            torch.cuda.empty_cache()
    return np.concatenate(out, axis=0)


# ---------------------------------------------------------------------------
# Main extraction
# ---------------------------------------------------------------------------

def extract_features(
    family: str,
    domain: str,
    layer: int,
    condition: str,
    output_dir: str,
    top_k: int = 50,
    explain_n: int = 10,
    activate_n: int = 10,
    nonactivate_n: int = 10,
    test_mode: bool = False,
):
    """
    Extract feature activations and build activating/nonactivating example sets.

    Returns path to output JSON or None on error.
    """
    os.makedirs(output_dir, exist_ok=True)
    suffix = "_TEST" if test_mode else ""
    out_path = os.path.join(output_dir, f"{family}_L{layer}_{condition}_features{suffix}.json")

    if os.path.exists(out_path):
        log(f"Features already exist, skipping: {out_path}")
        return out_path

    log("=" * 60)
    log(f"EXTRACT FEATURES: {family.upper()} {domain} L{layer} [{condition}]")
    log("=" * 60)

    if test_mode:
        top_k = 5
        log("TEST MODE: top_k=5", level="WARN")

    # Load SAE
    sae = _load_sae(family, domain, layer, condition)
    d_sae = sae.W_enc.shape[1] if hasattr(sae, "W_enc") else int(sae(torch.zeros(1, sae.cfg.d_in).to(DEVICE)).feature_acts.shape[-1])

    # ------------------------------------------------------------------ #
    # 1. Test split (for explain excerpts)
    # ------------------------------------------------------------------ #
    test_path = _test_file(family, domain, layer)
    log(f"Loading test split from {test_path}")
    test_data = torch.load(test_path, map_location="cpu", weights_only=False)
    test_acts = test_data["activations"].float()
    test_labels = test_data["labels"]

    if test_mode:
        test_acts = test_acts[:2000]
        test_labels = test_labels[:2000]

    test_texts = _get_texts(domain, "test")
    # Trim to available
    n_test = min(len(test_acts), len(test_texts))
    test_acts = test_acts[:n_test]
    test_labels = test_labels[:n_test]
    test_texts = test_texts[:n_test]

    log(f"Encoding test split ({n_test} samples)...")
    test_sparse = _encode_batch(sae, test_acts)  # [n_test, d_sae]

    # ------------------------------------------------------------------ #
    # 2. Find top-k features by activation frequency on test split
    # ------------------------------------------------------------------ #
    act_counts = (test_sparse > 0).sum(axis=0)
    top_feat_idx = np.argsort(act_counts)[::-1][:top_k]
    log(f"Top {top_k} features selected (freq {act_counts[top_feat_idx[0]]}–{act_counts[top_feat_idx[-1]]})")

    # ------------------------------------------------------------------ #
    # 3. OOD simulate datasets
    # ------------------------------------------------------------------ #
    ood_names = _TOXICITY_OOD if domain == "toxicity" else _SENTIMENT_OOD

    ood_sparse = {}
    ood_texts = {}
    ood_labels = {}
    for ds_name in ood_names:
        path = _ood_file(family, domain, layer, ds_name)
        if not os.path.exists(path):
            log(f"  SKIP {ds_name}: file not found", level="WARN")
            continue
        d = torch.load(path, map_location="cpu", weights_only=False)
        acts = d["activations"].float()
        labs = d["labels"]
        if test_mode:
            acts = acts[:500]
            labs = labs[:500]
        texts = _get_texts(domain, ds_name)
        n = min(len(acts), len(texts))
        acts = acts[:n]
        labs = labs[:n]
        texts = texts[:n]
        log(f"  Encoding {ds_name} ({n} samples)...")
        ood_sparse[ds_name] = _encode_batch(sae, acts)
        ood_texts[ds_name] = texts
        ood_labels[ds_name] = labs

    # ------------------------------------------------------------------ #
    # 4. Build per-feature data
    # ------------------------------------------------------------------ #
    log(f"Building feature excerpts for {top_k} features...")
    features = {}

    for rank, feat_idx in enumerate(tqdm(top_feat_idx, desc="Features", ncols=80)):
        feat_idx = int(feat_idx)

        # Explain excerpts: top-N activating from test split
        test_vals = test_sparse[:, feat_idx]
        top_pos = np.argsort(test_vals)[::-1][:explain_n]
        explain_excerpts = []
        max_act = float(np.max(test_vals))
        for pos in top_pos:
            if test_vals[pos] <= 0:
                break
            explain_excerpts.append({
                "text_idx": int(pos),
                "text": str(test_texts[pos]),
                "activation": float(test_vals[pos]),
                "label": int(test_labels[pos]),
            })

        if not explain_excerpts:
            continue

        # Per-dataset activating + nonactivating
        per_dataset = {}
        for ds_name, sparse in ood_sparse.items():
            vals = sparse[:, feat_idx]
            n_ds = len(vals)

            # Activating: top-activate_n by activation value (>0)
            active_mask = vals > 0
            active_idx = np.where(active_mask)[0]
            if len(active_idx) > 0:
                top_active = active_idx[np.argsort(vals[active_idx])[::-1][:activate_n]]
            else:
                top_active = np.array([], dtype=int)

            # Non-activating: random sample from zero-activation examples
            nonactive_idx = np.where(~active_mask)[0]
            rng = np.random.default_rng(seed=feat_idx)
            if len(nonactive_idx) > nonactivate_n:
                nonactive_idx = rng.choice(nonactive_idx, nonactivate_n, replace=False)

            texts_ds = ood_texts[ds_name]
            labs_ds = ood_labels[ds_name]

            per_dataset[ds_name] = {
                "activating": [
                    {
                        "text": str(texts_ds[i]),
                        "activation": float(vals[i]),
                        "label": int(labs_ds[i]),
                    }
                    for i in top_active
                ],
                "nonactivating": [
                    {
                        "text": str(texts_ds[i]),
                        "activation": float(vals[i]),
                        "label": int(labs_ds[i]),
                    }
                    for i in nonactive_idx
                ],
            }

        features[str(feat_idx)] = {
            "rank": rank,
            "feature_idx": feat_idx,
            "max_activation": max_act,
            "total_activations": int(act_counts[feat_idx]),
            "explain_excerpts": explain_excerpts,
            "per_dataset": per_dataset,
        }

    # ------------------------------------------------------------------ #
    # 5. Save
    # ------------------------------------------------------------------ #
    output = {
        "family": family,
        "domain": domain,
        "layer": layer,
        "condition": condition,
        "num_features": len(features),
        "d_sae": int(test_sparse.shape[1]),
        "test_mode": test_mode,
        "features": features,
    }
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    log(f"Saved {len(features)} features → {out_path}")
    del sae
    torch.cuda.empty_cache()
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family",    required=True, choices=["gemma", "llama"])
    parser.add_argument("--domain",    required=True, choices=["toxicity", "sentiment"])
    parser.add_argument("--layer",     required=True, type=int)
    parser.add_argument("--condition", required=True, choices=["base", "b0", "ft", "gsae"])
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--top_k",    type=int, default=50)
    parser.add_argument("--test",     action="store_true")
    args = parser.parse_args()

    out_dir = args.output_dir or f"./results/{args.domain}/{args.family}_autointerp"

    extract_features(
        family=args.family,
        domain=args.domain,
        layer=args.layer,
        condition=args.condition,
        output_dir=out_dir,
        top_k=args.top_k,
        test_mode=args.test,
    )


if __name__ == "__main__":
    main()
