#!/usr/bin/env python3
"""
EleutherAI Recall Score for auto-interp explanations.

Uses LLM to predict if each context should activate the feature.
Score = (TPR + TNR) / 2 (balanced accuracy)
"""

import argparse
import json
import os
import re
import time
import threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from tqdm import tqdm

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from autointerp.explain import make_azure_client, _chat_with_retry

TEMPERATURE = 0.7
MAX_TOKENS = 2048


def log(msg, level="INFO"):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] [{level}] {msg}")


RECALL_PROMPT = """You are evaluating whether a text should activate a neural network feature.

Feature explanation: "{explanation}"

Text: "{text}"

Based on the explanation, would this text activate the feature? Answer only YES or NO."""

BATCH_RECALL_PROMPT = """You are evaluating whether texts should activate a neural network feature.

Feature explanation: "{explanation}"

Evaluate each text below and answer YES or NO for each:
{texts_list}

Provide your answers as a numbered list, one per line, in format: N. YES or N. NO"""


def predict_activation(client, deployment: str, explanation: str, text: str) -> bool:
    """Ask LLM if the text should activate given the explanation."""
    prompt = RECALL_PROMPT.format(explanation=explanation, text=text[:500])

    try:
        response = _chat_with_retry(
            client, deployment,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
        )

        msg = response.choices[0].message
        answer = msg.content
        if not answer:
            rc = (getattr(msg, 'reasoning_content', None)
                  or (msg.model_extra.get('reasoning_content') if hasattr(msg, 'model_extra') else None))
            if rc:
                log(f"    predict_activation: content empty, falling back to reasoning_content "
                    f"(first 80 chars: {rc[:80]!r})", level="WARN")
                answer = rc
        if not answer:
            return False

        answer = answer.strip().upper()
        if "YES" in answer:
            return True
        elif "NO" in answer:
            return False
        return False

    except Exception as e:
        log(f"    API error: {e}", level="WARN")
        return False


def predict_batch(client, deployment: str, explanation: str, texts: list, batch_size: int = 10) -> list:
    """Evaluate multiple texts in batched API calls for efficiency."""
    all_predictions = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        texts_list = "\n".join([f"{j+1}. \"{t[:300]}\"" for j, t in enumerate(batch_texts)])
        prompt = BATCH_RECALL_PROMPT.format(explanation=explanation, texts_list=texts_list)

        try:
            response = _chat_with_retry(
                client, deployment,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=MAX_TOKENS * 2,
                temperature=TEMPERATURE,
            )
            msg = response.choices[0].message
            answer = msg.content
            if not answer:
                rc = (getattr(msg, 'reasoning_content', None)
                      or (msg.model_extra.get('reasoning_content') if hasattr(msg, 'model_extra') else None))
                if rc:
                    log(f"    predict_batch: content empty, falling back to reasoning_content "
                        f"(first 80 chars: {rc[:80]!r})", level="WARN")
                    answer = rc

            if not answer:
                all_predictions.extend([False] * len(batch_texts))
                continue

            batch_preds = parse_batch_response(answer, len(batch_texts))
            all_predictions.extend(batch_preds)

        except Exception as e:
            log(f"    Batch API error: {e}", level="WARN")
            for text in batch_texts:
                pred = predict_activation(client, deployment, explanation, text)
                all_predictions.append(pred)

    return all_predictions


def parse_batch_response(response: str, expected_count: int) -> list:
    """Parse numbered YES/NO responses from batch output."""
    predictions = []
    response_upper = response.upper()
    
    # Try to find numbered answers: "1. YES", "2. NO", etc.
    import re
    pattern = r'(\d+)\.\s*(YES|NO)'
    matches = re.findall(pattern, response_upper)
    
    if matches:
        # Sort by number and extract YES/NO
        sorted_matches = sorted(matches, key=lambda x: int(x[0]))
        for _, answer in sorted_matches[:expected_count]:
            predictions.append(answer == "YES")
    
    # Pad with False if we didn't get enough answers
    while len(predictions) < expected_count:
        predictions.append(False)
    
    return predictions[:expected_count]


def compute_recall_score(predictions: list, labels: list) -> dict:
    """
    Compute recall score as balanced accuracy.
    
    Score = (TPR + TNR) / 2
    where TPR = TP / P and TNR = TN / N
    """
    tp = sum(1 for p, l in zip(predictions, labels) if p == True and l == True)
    tn = sum(1 for p, l in zip(predictions, labels) if p == False and l == False)
    fp = sum(1 for p, l in zip(predictions, labels) if p == True and l == False)
    fn = sum(1 for p, l in zip(predictions, labels) if p == False and l == True)
    
    # Compute rates
    p = tp + fn  # Total positives
    n = tn + fp  # Total negatives
    
    tpr = tp / p if p > 0 else 0.0
    tnr = tn / n if n > 0 else 0.0
    
    balanced_acc = (tpr + tnr) / 2
    
    return {
        'balanced_accuracy': float(balanced_acc),
        'tpr': float(tpr),
        'tnr': float(tnr),
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn,
        'n_samples': len(predictions)
    }


def score_recall(
    family: str,
    layer: int,
    sae_type: str,
    input_dir: str,
    output_dir: str,
    domain: str = None,
    deployment: str = None,
    test_mode: bool = False,
    workers: int = 10,
    # Legacy params kept for backward compat (ignored)
    api_url: str = None,
    model: str = None,
):
    """Compute recall scores for all features using LLM."""
    log("=" * 60)
    log(f"RECALL SCORE: {family.upper()} Layer {layer} ({sae_type.upper()})")
    if test_mode:
        log(">>> TEST MODE ENABLED <<<", level="WARN")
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
    
    if test_mode:
        # Limit to 3 features
        feature_ids = list(features.keys())[:3]
        features = {k: features[k] for k in feature_ids}
        log(f"  TEST MODE: Limited to {len(features)} features")
    
    log(f"Features to score: {len(features)}")
    
    # Connect to Azure OpenAI
    client, deployment = make_azure_client(deployment)
    log(f"Connected to Azure — deployment: {deployment}")
    
    # Checkpoint file for resume capability
    os.makedirs(output_dir, exist_ok=True)
    suffix = "_TEST" if test_mode else ""
    checkpoint_file = os.path.join(output_dir, f"{family}_L{layer}_{sae_type}_recall_checkpoint{suffix}.json")
    output_file = os.path.join(output_dir, f"{family}_L{layer}_{sae_type}_recall_scores{suffix}.json")
    
    # Load existing checkpoint if available
    scores = {}
    total_api_calls = 0
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, 'r') as f:
            checkpoint = json.load(f)
            scores = checkpoint.get('scores', {})
            total_api_calls = checkpoint.get('total_api_calls', 0)
        log(f"Resuming from checkpoint: {len(scores)} features already scored")
    
    # Score each feature (parallel across features, batched within)
    to_score = {fid: feat for fid, feat in features.items() if fid not in scores}
    log(f"Computing recall scores — {len(to_score)} features, {workers} workers…")

    save_lock = threading.Lock()
    api_calls_counter = [total_api_calls]  # mutable for closure

    def _score_feature(fid, feat):
        explanation = feat.get('explanation', '')
        if not explanation:
            return fid, None, 0

        per_dataset = {}
        calls = 0
        max_samples = 5 if test_mode else 50

        for ds_name, ds_data in feat.get('per_dataset', {}).items():
            act_texts    = [ex['text'] for ex in ds_data.get('activating',    [])[:max_samples]]
            nonact_texts = [ex['text'] for ex in ds_data.get('nonactivating', [])[:max_samples]]

            act_preds    = predict_batch(client, deployment, explanation, act_texts,    batch_size=10)
            nonact_preds = predict_batch(client, deployment, explanation, nonact_texts, batch_size=10)

            predictions = act_preds + nonact_preds
            labels      = [True] * len(act_preds) + [False] * len(nonact_preds)
            calls      += (len(act_texts) + len(nonact_texts) + 9) // 10

            result = compute_recall_score(predictions, labels)
            per_dataset[ds_name] = result
            log(f"  [{fid}] {ds_name}: ba={result['balanced_accuracy']:.3f} "
                f"TPR={result['tpr']:.3f} TNR={result['tnr']:.3f}")

        balanced_accs = [v['balanced_accuracy'] for v in per_dataset.values()]
        overall = float(np.mean(balanced_accs)) if balanced_accs else 0.5
        entry = {
            'feature_idx':              fid,
            'explanation':              explanation[:100] + ('…' if len(explanation) > 100 else ''),
            'per_dataset':              per_dataset,
            'overall_balanced_accuracy': overall,
        }
        return fid, entry, calls

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_score_feature, fid, feat): fid
                   for fid, feat in to_score.items()}
        for future in tqdm(as_completed(futures), total=len(futures),
                           desc="Recall", ncols=80):
            fid, entry, calls = future.result()
            if entry is None:
                log(f"  Feature {fid}: no explanation, skipped", level="WARN")
                continue
            with save_lock:
                scores[fid] = entry
                api_calls_counter[0] += calls
                checkpoint_data = {
                    'family': family, 'layer': layer, 'sae_type': sae_type,
                    'total_api_calls': api_calls_counter[0],
                    'scores': scores,
                }
                with open(checkpoint_file, 'w') as f:
                    json.dump(checkpoint_data, f)
            log(f"  [{fid}] overall={entry['overall_balanced_accuracy']:.3f}")

    total_api_calls = api_calls_counter[0]
    
    # Save final result and remove checkpoint
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
    
    output_data = {
        'family': family,
        'domain': domain,
        'layer': layer,
        'sae_type': sae_type,
        'deployment': deployment,
        'temperature': TEMPERATURE,
        'test_mode': test_mode,
        'num_features': len(scores),
        'total_api_calls': total_api_calls,
        'mean_overall_balanced_accuracy': float(np.mean([s['overall_balanced_accuracy'] for s in scores.values()])) if scores else 0.0,
        'scores': scores
    }
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    log(f"\nSaved to {output_file}")
    
    # Summary
    log("")
    log("=" * 60)
    log("RECALL SCORE SUMMARY")
    log("=" * 60)
    log(f"  Features scored: {len(scores)}")
    log(f"  Total API calls: {total_api_calls}")
    log(f"  Mean overall balanced accuracy: {output_data['mean_overall_balanced_accuracy']:.4f}")
    
    # Per-dataset summary
    datasets = list(next(iter(scores.values()))['per_dataset'].keys()) if scores else []
    for ds in datasets:
        ds_accs = [s['per_dataset'][ds]['balanced_accuracy'] for s in scores.values() if ds in s['per_dataset']]
        log(f"  {ds}: mean = {np.mean(ds_accs):.4f}" if ds_accs else f"  {ds}: N/A")
    
    return output_file


def main():
    parser = argparse.ArgumentParser(description="Compute EleutherAI recall scores")
    parser.add_argument('--family', type=str, required=True, choices=['gemma', 'llama'])
    parser.add_argument('--layer', type=int, required=True)
    parser.add_argument('--sae_type', type=str, required=True, choices=['base', 'b0', 'ft', 'gsae'])
    parser.add_argument('--input_dir', type=str, default='./results/autointerp')
    parser.add_argument('--output_dir', type=str, default='./results/autointerp')
    parser.add_argument('--deployment', type=str, default=None,
                        help='Azure deployment name (default: AZURE_OPENAI_DEPLOYMENT env var)')
    parser.add_argument('--test', action='store_true', help='Test mode: 3 features, 5 samples each')
    
    args = parser.parse_args()
    
    log("Starting recall scoring")
    
    score_recall(
        family=args.family,
        layer=args.layer,
        sae_type=args.sae_type,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        deployment=args.deployment,
        test_mode=args.test,
    )
    
    log("Recall scoring complete!")


if __name__ == "__main__":
    main()
