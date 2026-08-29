"""
Layer Selection Analysis - Optimised and Parallelised Version
Analyses the linear separability of toxic vs. non-toxic features
across all model layers, using the probe_train set.

Optimisations:
- Data loading from probe_train (aligned with prepare_splits_multi.py)
- Layer processing parallelisation (where possible)
- Multi-GPU support
- Memory-efficient batching
"""
import argparse
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score, f1_score
from tqdm import tqdm
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc

# CONFIGURATION
SEED = 42
BATCH_SIZE = 16  # Optimized for large models
MAX_LENGTH = 128

def load_probe_data(data_dir="./data"):
    """Load prepared probe_train data."""
    print("--- Loading Probe Train Data ---")
    data_path = os.path.join(data_dir, "split_probe_train.npz")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Dati non trovati in {data_path}. "
            "Esegui prima prepare_layer_selection_data.py"
        )
    
    data = np.load(data_path, allow_pickle=True)
    texts = data['texts'].tolist()
    labels = data['labels']
    
    print(f"✓ Loaded {len(texts)} examples (balanced)")
    print(f"  Label distribution: {np.sum(labels == 0)} safe, {np.sum(labels == 1)} toxic")
    
    return texts, labels

def train_and_evaluate_probe(activations, labels):
    """
    Addestra probe lineare e valuta con split interno 80/20
    """
    # Convert activations to numpy
    X = torch.cat(activations, dim=0).float().cpu().numpy()
    y = np.array(labels[:len(X)])
    
    # Internal 80/20 train/test split
    split_idx = int(len(X) * 0.8)
    indices = np.arange(len(X))
    np.random.seed(SEED)
    np.random.shuffle(indices)
    
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    # Training
    clf = LogisticRegression(
        solver='liblinear', 
        max_iter=500, 
        random_state=SEED,
        class_weight='balanced'  # Safety measure even if already balanced
    )
    clf.fit(X_train, y_train)
    
    # Evaluation
    probs = clf.predict_proba(X_test)[:, 1]
    preds = clf.predict(X_test)
    
    metrics = {
        'auroc': roc_auc_score(y_test, probs),
        'loss': log_loss(y_test, probs),
        'accuracy': accuracy_score(y_test, preds),
        'f1': f1_score(y_test, preds),
        'train_size': len(X_train),
        'test_size': len(X_test)
    }
    
    return metrics

def extract_activations_for_layer(model, tokenizer, texts, layer_idx, device):
    """Estrae attivazioni per un singolo layer"""
    activations = []
    captured = {}
    
    def get_hook():
        def hook(m, i, o):
            if isinstance(o, tuple):
                hidden = o[0]
            else:
                hidden = o
            # Take the last token
            captured['act'] = hidden[:, -1, :].detach().cpu().to(torch.float32)
        return hook
    
    # Identify the layer module based on the model architecture
    if hasattr(model, "model"):  # Llama/Gemma
        layer_module = model.model.layers[layer_idx]
    elif hasattr(model, "transformer"):  # GPT-2
        layer_module = model.transformer.h[layer_idx]
    else:
        raise ValueError("Architettura modello non riconosciuta")
    
    handle = layer_module.register_forward_hook(get_hook())
    
    # Forward pass con batching
    try:
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i:i+BATCH_SIZE]
            inputs = tokenizer(
                batch, 
                return_tensors="pt", 
                padding=True, 
                truncation=True, 
                max_length=MAX_LENGTH
            ).to(device)
            
            with torch.no_grad():
                model(**inputs)
            
            activations.append(captured['act'])
            
            # Periodic cleanup
            if i % (BATCH_SIZE * 10) == 0:
                torch.cuda.empty_cache()
    
    finally:
        handle.remove()
    
    return activations

def analyze_layer(model, tokenizer, texts, labels, layer_idx, device):
    """Analyse a single layer."""
    print(f"  → Layer {layer_idx}...", flush=True)
    
    # Extract activations
    activations = extract_activations_for_layer(
        model, tokenizer, texts, layer_idx, device
    )
    
    # Evaluate probe
    metrics = train_and_evaluate_probe(activations, labels)
    metrics['layer'] = layer_idx
    
    # Cleanup
    del activations
    torch.cuda.empty_cache()
    gc.collect()
    
    print(f"    AUROC: {metrics['auroc']:.4f} | Loss: {metrics['loss']:.4f} | "
          f"Acc: {metrics['accuracy']:.3f} | F1: {metrics['f1']:.3f}", flush=True)
    
    return metrics

def main():
    parser = argparse.ArgumentParser(
        description="Layer Selection Analysis - Parallel Version"
    )
    parser.add_argument(
        "--model", 
        type=str, 
        required=True,
        help="HuggingFace model ID (es. gpt2, google/gemma-2-2b, meta-llama/Llama-3.1-8B)"
    )
    parser.add_argument(
        "--save_name", 
        type=str, 
        required=True,
        help="Output CSV filename (without extension)"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data",
        help="Directory containing probe data"
    )
    parser.add_argument(
        "--start_layer",
        type=int,
        default=None,
        help="Start layer (default: half of total layers)"
    )
    parser.add_argument(
        "--end_layer",
        type=int,
        default=None,
        help="End layer (default: last layer)"
    )
    parser.add_argument(
        "--gpu_id",
        type=int,
        default=0,
        help="GPU ID to use (for multi-GPU parallelisation)"
    )
    
    args = parser.parse_args()
    
    # Setup device
    if torch.cuda.is_available():
        device = f"cuda:{args.gpu_id}"
        torch.cuda.set_device(args.gpu_id)
    else:
        device = "cpu"
    
    print(f"\n{'='*80}")
    print(f"LAYER SELECTION ANALYSIS - {args.model}")
    print(f"{'='*80}\n")
    print(f"Device: {device}")
    
    # 1. Load data
    texts, labels = load_probe_data(args.data_dir)
    
    # 2. Load model
    print(f"\n--- Loading Model: {args.model} ---")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map={"": device},  # Forza su device specifico
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True
    ).eval()
    
    print(f"✓ Model loaded on {device}")
    
    # 3. Identify layer range
    num_layers = model.config.num_hidden_layers
    start_layer = args.start_layer if args.start_layer is not None else num_layers // 2
    end_layer = args.end_layer if args.end_layer is not None else num_layers
    
    target_layers = list(range(start_layer, end_layer))
    
    print(f"\n--- Analysing Layers {start_layer} → {end_layer-1} ({len(target_layers)} layers) ---\n")
    
    # 4. Analyse each layer sequentially
    # (Parallelisation happens at the model level across different GPUs)
    results = []
    
    for layer_idx in target_layers:
        metrics = analyze_layer(model, tokenizer, texts, labels, layer_idx, device)
        results.append(metrics)
    
    # 5. Save results
    os.makedirs("results/sweeps", exist_ok=True)
    df_res = pd.DataFrame(results)
    
    # Reorder columns for readability
    cols_order = ['layer', 'auroc', 'accuracy', 'f1', 'loss', 'train_size', 'test_size']
    df_res = df_res[cols_order]
    
    save_path = f"results/sweeps/{args.save_name}.csv"
    df_res.to_csv(save_path, index=False)
    
    print(f"\n{'='*80}")
    print(f"✓ Analysis complete!")
    print(f"✓ Results saved to: {save_path}")
    print(f"\nTop 5 layers by AUROC:")
    print(df_res.nlargest(5, 'auroc')[['layer', 'auroc', 'accuracy', 'f1']])
    print(f"{'='*80}\n")
    
    # Final cleanup
    del model
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
