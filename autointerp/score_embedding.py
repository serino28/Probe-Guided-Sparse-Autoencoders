#!/usr/bin/env python3
"""
EleutherAI Embedding Score for auto-interp explanations.

Uses multilingual sentence embeddings to compute AUC:
- Embed explanation + all contexts
- Cosine similarity between explanation and each context
- AUC with activating=1, non-activating=0 as labels
"""

# Force offline mode for HF (compute nodes have no internet)
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import argparse
import json
import numpy as np
from datetime import datetime
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
from sentence_transformers import SentenceTransformer

# Multilingual embedding model (E5-large, well supported)
# Local path (downloaded via wget, no HF hub required)
EMBEDDING_MODEL = os.environ.get(
    'EMBEDDING_MODEL_PATH',
    '/leonardo_work/IscrC_mansafe/cache/multilingual-e5-large'
)


def log(msg, level="INFO"):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] [{level}] {msg}", flush=True)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def compute_embedding_score(
    explanation_emb: np.ndarray,
    activating_embs: np.ndarray,
    nonactivating_embs: np.ndarray
) -> dict:
    """
    Compute embedding score as AUC.
    
    Args:
        explanation_emb: Embedding of the explanation text
        activating_embs: Embeddings of activating contexts (n_act, dim)
        nonactivating_embs: Embeddings of non-activating contexts (n_nonact, dim)
    
    Returns:
        Dictionary with AUC and other metrics
    """
    # Compute cosine similarities
    act_sims = [cosine_similarity(explanation_emb, emb) for emb in activating_embs]
    nonact_sims = [cosine_similarity(explanation_emb, emb) for emb in nonactivating_embs]
    
    # Create labels and predictions for AUC
    labels = [1] * len(act_sims) + [0] * len(nonact_sims)
    predictions = act_sims + nonact_sims
    
    # Compute AUC
    if len(set(labels)) < 2:
        # Only one class present
        auc = 0.5
    else:
        try:
            auc = roc_auc_score(labels, predictions)
        except ValueError:
            auc = 0.5
    
    return {
        'auc': float(auc),
        'mean_activating_sim': float(np.mean(act_sims)) if act_sims else 0.0,
        'mean_nonactivating_sim': float(np.mean(nonact_sims)) if nonact_sims else 0.0,
        'n_activating': len(act_sims),
        'n_nonactivating': len(nonact_sims)
    }


def score_embedding(
    family: str,
    layer: int,
    sae_type: str,
    input_dir: str,
    output_dir: str,
    domain: str = None,
    test_mode: bool = False,
):
    """Compute embedding scores for all features."""
    log("=" * 60)
    log(f"EMBEDDING SCORE: {family.upper()} Layer {layer} ({sae_type.upper()})")
    log("=" * 60)
    
    # Load extended features
    suffix = "_TEST" if test_mode else ""
    input_file = os.path.join(input_dir, f"{family}_L{layer}_{sae_type}_features_extended{suffix}.json")
    
    if not os.path.exists(input_file):
        log(f"Extended features not found: {input_file}", level="ERROR")
        log("Run resample_features.py first!", level="ERROR")
        return None
    
    with open(input_file) as f:
        data = json.load(f)
    
    features = data['features']
    log(f"Features to score: {len(features)}")
    
    # Load embedding model
    log(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    log("  Model loaded!")
    
    # Score each feature
    log("Computing embedding scores...")
    scores = {}
    total_features = len(features)

    for i, (fid, feat) in enumerate(features.items(), 1):
        explanation = feat.get('explanation', '')

        if not explanation:
            log(f"  [{i}/{total_features}] Feature {fid}: No explanation, skipping", level="WARN")
            continue

        log(f"  [{i}/{total_features}] Feature {fid} ...")

        # Embed explanation
        explanation_emb = model.encode(explanation, convert_to_numpy=True)

        # Score per dataset
        per_dataset = {}

        for ds_name, ds_data in feat.get('per_dataset', {}).items():
            activating = ds_data.get('activating', [])
            nonactivating = ds_data.get('nonactivating', [])

            if not activating:
                per_dataset[ds_name] = {
                    'auc': 0.5,
                    'n_activating': 0,
                    'n_nonactivating': len(nonactivating)
                }
                log(f"    {ds_name}: no activating examples, AUC=0.5")
                continue

            # Get texts
            act_texts = [ex['text'] for ex in activating]
            nonact_texts = [ex['text'] for ex in nonactivating]

            # Embed contexts
            act_embs = model.encode(act_texts, convert_to_numpy=True, show_progress_bar=False)
            nonact_embs = model.encode(nonact_texts, convert_to_numpy=True, show_progress_bar=False) if nonact_texts else np.array([])

            # Compute score
            result = compute_embedding_score(explanation_emb, act_embs, nonact_embs)
            per_dataset[ds_name] = result
            log(f"    {ds_name}: AUC={result['auc']:.3f}  (act={result['n_activating']}, non={result['n_nonactivating']})")

        # Compute overall mean
        aucs = [v['auc'] for v in per_dataset.values()]
        overall_auc = float(np.mean(aucs)) if aucs else 0.5
        log(f"  → overall AUC={overall_auc:.3f}")
        
        scores[fid] = {
            'feature_idx': fid,
            'explanation': explanation[:100] + '...' if len(explanation) > 100 else explanation,
            'per_dataset': per_dataset,
            'overall_auc': overall_auc
        }
    
    # Save
    os.makedirs(output_dir, exist_ok=True)
    suffix = "_TEST" if test_mode else ""
    output_file = os.path.join(output_dir, f"{family}_L{layer}_{sae_type}_embedding_scores{suffix}.json")
    
    output_data = {
        'family': family,
        'domain': domain,
        'layer': layer,
        'sae_type': sae_type,
        'test_mode': test_mode,
        'embedding_model': EMBEDDING_MODEL,
        'num_features': len(scores),
        'mean_overall_auc': float(np.mean([s['overall_auc'] for s in scores.values()])) if scores else 0.0,
        'scores': scores
    }
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    log(f"Saved to {output_file}")
    
    # Summary
    log("")
    log("EMBEDDING SCORE SUMMARY")
    log(f"  Features scored: {len(scores)}")
    log(f"  Mean overall AUC: {output_data['mean_overall_auc']:.4f}")
    
    # Per-dataset summary
    datasets = list(next(iter(scores.values()))['per_dataset'].keys()) if scores else []
    for ds in datasets:
        ds_aucs = [s['per_dataset'][ds]['auc'] for s in scores.values() if ds in s['per_dataset']]
        log(f"  {ds}: mean AUC = {np.mean(ds_aucs):.4f}" if ds_aucs else f"  {ds}: N/A")
    
    return output_file


def main():
    parser = argparse.ArgumentParser(description="Compute EleutherAI embedding scores")
    parser.add_argument('--family', type=str, required=True, choices=['gemma', 'llama'])
    parser.add_argument('--layer', type=int, required=True)
    parser.add_argument('--sae_type', type=str, required=True, choices=['base', 'b0', 'ft', 'gsae'])
    parser.add_argument('--input_dir', type=str, default='./results/autointerp')
    parser.add_argument('--output_dir', type=str, default='./results/autointerp')
    
    args = parser.parse_args()
    
    log("Starting embedding scoring")
    
    score_embedding(
        args.family,
        args.layer,
        args.sae_type,
        args.input_dir,
        args.output_dir
    )
    
    log("Embedding scoring complete!")


if __name__ == "__main__":
    main()
