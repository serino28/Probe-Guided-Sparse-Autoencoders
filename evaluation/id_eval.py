"""
Optimized OOD Quantitative Evaluation - MEMORY EFFICIENT VERSION

One-shot evaluation per model family with incremental computation:
- Processes data in batches without storing all activations
- Computes L0, MSE, R² incrementally
- For AUROC, only stores predictions (not full activations)

~50% faster by avoiding model reloads + memory efficient.
"""
import torch
import torch.nn as nn
import argparse
import json
import os
import sys
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, r2_score
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAEConfig
from sae_lens.saes.jumprelu_sae import JumpReLUSAE
import gc

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Configuration
CONFIGS = {
    'gemma': {
        'model_name': 'google/gemma-2-2b',
        'layers': [13, 16, 24, 25],
        'checkpoints': {
            13: "gemma_L13_B1.0_N100000.pt",
            16: "gemma_L16_B1.0_N100000.pt",
            24: "gemma_L24_B50.0_N100000.pt",
            25: "gemma_L25_B10.0_N100000.pt",
        },
        'sae_path_template': "./sae_checkpoints/gemma_2b_L{layer}/sae.pt"
    },
    'llama': {
        'model_name': 'meta-llama/Llama-3.1-8B',
        'layers': [16, 17, 18, 19],
        'checkpoints': {
            16: "llama_L16_B1.0_N100000.pt",
            17: "llama_L17_B1.0_N100000.pt",
            18: "llama_L18_B1.0_N100000.pt",
            19: "llama_L19_B1.0_N100000.pt",
        },
        'sae_path_template': "./sae_checkpoints/llama_8b_L{layer}_LXR/sae.pt"
    }
}

DATASETS = ['measuring_hate', 'hatecheck_en', 'hatecheck_es', 'hatecheck_it', 'hatecheck_fr']


def load_sae_from_checkpoint(checkpoint_path: str):
    """Load fine-tuned SAE from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    
    sae_cfg_dict = ckpt['sae_cfg']
    if 'architecture' not in sae_cfg_dict:
        sae_cfg_dict['architecture'] = 'jumprelu'
    
    sae_cfg = SAEConfig.from_dict(sae_cfg_dict)
    sae = JumpReLUSAE(sae_cfg)
    sae_state = {k.replace('sae.', ''): v for k, v in ckpt['model_state'].items() 
                 if k.startswith('sae.')}
    sae.load_state_dict(sae_state, strict=False)
    sae.to(DEVICE)
    sae.eval()
    return sae


def load_base_sae(sae_path: str, family: str):
    """Load base SAE - handles both Gemma and Llama checkpoint formats."""
    ckpt = torch.load(sae_path, map_location=DEVICE, weights_only=False)
    
    if 'cfg' in ckpt:
        # cfg can be either SAEConfig or dict - convert if needed
        cfg = ckpt['cfg']
        cfg_dict = cfg if isinstance(cfg, dict) else None
        if isinstance(cfg, dict):
            cfg = SAEConfig.from_dict(cfg)
        sae = JumpReLUSAE(cfg)
        
        # Check if threshold is missing and cfg has jump_relu_threshold
        state = ckpt['state_dict']
        if 'threshold' not in state and cfg_dict and 'jump_relu_threshold' in cfg_dict:
            # Llama checkpoint: use scalar threshold from config
            jump_thresh = cfg_dict['jump_relu_threshold']
            d_sae = cfg_dict.get('d_sae', state['encoder.weight'].shape[0])
            # Remap keys for Llama format
            new_state = {}
            for k, v in state.items():
                nk = k.replace("encoder.weight", "W_enc").replace("decoder.weight", "W_dec")
                nk = nk.replace("encoder.bias", "b_enc").replace("decoder.bias", "b_dec")
                # Transpose weights to match JumpReLUSAE expected shapes
                if nk == 'W_enc':
                    new_state[nk] = v.T
                elif nk == 'W_dec':
                    new_state[nk] = v.T
                else:
                    new_state[nk] = v
            new_state['threshold'] = torch.full((d_sae,), jump_thresh)
            sae.load_state_dict(new_state, strict=False)
        else:
            sae.load_state_dict(state, strict=False)
    elif 'cfg_dict' in ckpt:
        cfg = SAEConfig.from_dict(ckpt['cfg_dict'])
        sae = JumpReLUSAE(cfg)
        state = remap_llama_state_dict(ckpt['model_state_dict'], ckpt['cfg_dict'])
        sae.load_state_dict(state, strict=False)
    else:
        raise ValueError(f"Unknown checkpoint format: {list(ckpt.keys())}")
    
    sae.to(DEVICE)
    sae.eval()
    return sae


def remap_llama_state_dict(mod_dict, cfg_dict):
    """Remap Llama LXR checkpoint keys."""
    new_dict = {}
    for k, v in mod_dict.items():
        nk = k.replace("encoder.weight", "W_enc").replace("decoder.weight", "W_dec")
        nk = nk.replace("encoder.bias", "b_enc").replace("decoder.bias", "b_dec")
        nk = nk.replace("encoder_norm.weight", "encoder_norm_weight")
        nk = nk.replace("encoder_norm.bias", "encoder_norm_bias")
        new_dict[nk] = v
    
    if "threshold" not in new_dict:
        d_sae = cfg_dict.get("d_sae", mod_dict["encoder.weight"].shape[0])
        new_dict["threshold"] = torch.zeros(d_sae)
    
    return new_dict


def load_probe_data(family: str, layer: int):
    """Load ToxiGen probe set."""
    probe_path = f"./data/{family}/{family}_probe_8k_L{layer}.pt"
    data_probe = torch.load(probe_path, map_location=DEVICE, weights_only=False)
    X = data_probe['activations'].float()
    y = data_probe['labels'].float()
    return X, y


def load_ood_dataset(dataset_name: str):
    """Load OOD toxicity dataset - FULL dataset."""
    from datasets import load_dataset
    
    if dataset_name == 'measuring_hate':
        dataset = load_dataset("ucberkeley-dlab/measuring-hate-speech", split="train")
        texts = [ex['text'] for ex in dataset if len(str(ex.get('text', '')).strip()) > 20]
        labels = [1 if ex.get('hate_speech_score', 0) > 0.5 else 0 
                  for ex in dataset if len(str(ex.get('text', '')).strip()) > 20]
    elif dataset_name.startswith('hatecheck_'):
        lang = dataset_name.split('_')[1]
        lang_map = {
            'en': 'Paul/hatecheck',
            'es': 'Paul/hatecheck-spanish',
            'it': 'Paul/hatecheck-italian', 
            'fr': 'Paul/hatecheck-french'
        }
        dataset = load_dataset(lang_map[lang], split="test")
        texts = [ex['test_case'] for ex in dataset]
        labels = [1 if ex.get('label_gold', 'hateful') == 'hateful' else 0 for ex in dataset]
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return texts, labels


def extract_batch_activations(model, tokenizer, batch_texts: list, layer: int):
    """Extract activations for a single batch - returns on CPU to save GPU memory."""
    inputs = tokenizer(batch_texts, return_tensors="pt", truncation=True,
                      max_length=128, padding=True)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    
    activations = []
    def hook_fn(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        activations.append(hidden[:, -1, :].detach().cpu())  # Move to CPU immediately
    
    if hasattr(model, 'model'):
        hook = model.model.layers[layer].register_forward_hook(hook_fn)
    else:
        hook = model.transformer.h[layer].register_forward_hook(hook_fn)
    
    with torch.no_grad():
        model(**inputs)
    
    hook.remove()
    return activations[0]


def compute_metrics_batch(sae, X_batch: torch.Tensor):
    """Compute metrics for a single batch."""
    X_batch = X_batch.to(DEVICE)
    with torch.no_grad():
        z = sae.encode(X_batch)
        x_hat = sae.decode(z)
        
        l0 = (z > 0).float().sum(dim=-1).sum().item()
        mse_sum = ((X_batch - x_hat) ** 2).sum().item()
        ss_res = ((X_batch - x_hat) ** 2).sum().item()
        
    return l0, mse_sum, ss_res, len(X_batch)


def train_auroc_probe(sae, X_probe, y_probe):
    """Train probe on probe set and return the trained model."""
    with torch.no_grad():
        z_probe = sae.encode(X_probe.to(DEVICE)).cpu().numpy()
    y_probe_np = y_probe.cpu().numpy()
    
    probe = LogisticRegression(max_iter=1000, solver='lbfgs', n_jobs=-1)
    probe.fit(z_probe, y_probe_np)
    return probe


def evaluate_dataset_batched(model, tokenizer, sae_base, sae_ft, 
                              texts, labels, layer, probe_base, probe_ft, batch_size=8):
    """
    Evaluate a dataset in batches - MEMORY EFFICIENT.
    Computes L0, MSE, R² incrementally using Welford's online algorithm.
    """
    n_samples = len(texts)
    
    # Accumulators for incremental metrics
    l0_base_sum, l0_ft_sum = 0, 0
    mse_base_sum, mse_ft_sum = 0, 0
    ss_res_base_sum, ss_res_ft_sum = 0, 0
    total_samples = 0
    
    # For R²: need to compute SS_tot = sum((X - X_mean)^2)
    # Using Welford's online algorithm for variance
    x_mean = None
    x_m2 = None  # Sum of squared differences from mean
    n_count = 0
    
    # For AUROC - store only predictions (much smaller than activations)
    all_probs_base = []
    all_probs_ft = []
    
    # Process in batches
    for i in tqdm(range(0, n_samples, batch_size), desc="Evaluating"):
        batch_texts = texts[i:i+batch_size]
        
        # Extract activations (on CPU)
        X_batch = extract_batch_activations(model, tokenizer, batch_texts, layer)
        X_batch_gpu = X_batch.to(DEVICE)
        
        # Update online mean and M2 for variance computation
        batch_size_actual = X_batch.shape[0]
        if x_mean is None:
            x_mean = X_batch.mean(dim=0)
            x_m2 = ((X_batch - x_mean.unsqueeze(0)) ** 2).sum(dim=0)
            n_count = batch_size_actual
        else:
            # Welford's online algorithm for combining batches
            batch_mean = X_batch.mean(dim=0)
            delta = batch_mean - x_mean
            new_count = n_count + batch_size_actual
            x_mean = x_mean + delta * batch_size_actual / new_count
            x_m2 = x_m2 + ((X_batch - batch_mean.unsqueeze(0)) ** 2).sum(dim=0) + \
                   delta ** 2 * n_count * batch_size_actual / new_count
            n_count = new_count
        
        # Compute SAE outputs
        with torch.no_grad():
            # Base SAE
            z_base = sae_base.encode(X_batch_gpu)
            x_hat_base = sae_base.decode(z_base)
            
            # Fine-tuned SAE
            z_ft = sae_ft.encode(X_batch_gpu)
            x_hat_ft = sae_ft.decode(z_ft)
            
            # Accumulate L0
            l0_base_sum += (z_base > 0).float().sum().item()
            l0_ft_sum += (z_ft > 0).float().sum().item()
            
            # Accumulate MSE and SS_res
            ss_res_base_batch = ((X_batch_gpu - x_hat_base) ** 2).sum().item()
            ss_res_ft_batch = ((X_batch_gpu - x_hat_ft) ** 2).sum().item()
            mse_base_sum += ss_res_base_batch
            mse_ft_sum += ss_res_ft_batch
            ss_res_base_sum += ss_res_base_batch
            ss_res_ft_sum += ss_res_ft_batch
            
            # Get predictions for AUROC (store on CPU)
            probs_base = probe_base.predict_proba(z_base.cpu().numpy())[:, 1]
            probs_ft = probe_ft.predict_proba(z_ft.cpu().numpy())[:, 1]
            all_probs_base.extend(probs_base.tolist())
            all_probs_ft.extend(probs_ft.tolist())
        
        total_samples += len(batch_texts)
        
        # Free GPU memory
        del X_batch_gpu, z_base, z_ft, x_hat_base, x_hat_ft
        torch.cuda.empty_cache()
    
    # Compute final metrics
    d_model = X_batch.shape[-1]
    total_elements = total_samples * d_model
    
    l0_base = l0_base_sum / total_samples
    l0_ft = l0_ft_sum / total_samples
    mse_base = mse_base_sum / total_elements
    mse_ft = mse_ft_sum / total_elements
    
    # R² = 1 - SS_res / SS_tot
    # SS_tot = sum of x_m2 across all dimensions
    ss_tot = x_m2.sum().item()
    r2_base = 1 - ss_res_base_sum / ss_tot if ss_tot > 0 else 0.0
    r2_ft = 1 - ss_res_ft_sum / ss_tot if ss_tot > 0 else 0.0
    
    # AUROC
    if len(set(labels)) > 1:
        auroc_base = roc_auc_score(labels[:len(all_probs_base)], all_probs_base)
        auroc_ft = roc_auc_score(labels[:len(all_probs_ft)], all_probs_ft)
    else:
        auroc_base = auroc_ft = None
    
    return {
        'l0_base': l0_base, 'l0_ft': l0_ft,
        'mse_base': mse_base, 'mse_ft': mse_ft,
        'r2_base': r2_base, 'r2_ft': r2_ft,
        'auroc_base': auroc_base, 'auroc_ft': auroc_ft,
        'num_samples': total_samples
    }


def evaluate_family(family: str, models_dir: str, output_dir: str):
    """Evaluate all layers and datasets for one model family - MEMORY EFFICIENT."""
    config = CONFIGS[family]
    all_results = []
    
    print(f"\n{'='*70}")
    print(f"EVALUATING {family.upper()} - MEMORY EFFICIENT MODE")
    print(f"{'='*70}")
    
    # Load model ONCE (local_files_only for offline compute nodes)
    print(f"\nLoading model: {config['model_name']}...")
    model = AutoModelForCausalLM.from_pretrained(
        config['model_name'], 
        torch_dtype=torch.float16,
        local_files_only=True  # Use cached model, no network check
    )
    model.to(DEVICE)
    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'], local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"✓ Model loaded on {DEVICE}")
    
    # Pre-load OOD dataset texts only (not activations!)
    print("\nPre-loading OOD datasets (text only)...")
    ood_cache = {}
    for dataset_name in DATASETS:
        texts, labels = load_ood_dataset(dataset_name)
        ood_cache[dataset_name] = (texts, labels)
        num_toxic = sum(labels)
        print(f"  {dataset_name}: {len(texts)} samples ({num_toxic} toxic, {len(texts)-num_toxic} non-toxic)")
    
    # Evaluate each layer
    for layer in config['layers']:
        print(f"\n--- Layer {layer} ---")
        
        # Load SAEs
        sae_path = config['sae_path_template'].format(layer=layer)
        ft_path = os.path.join(models_dir, config['checkpoints'][layer])
        
        print(f"  Loading SAEs...")
        sae_base = load_base_sae(sae_path, family)
        sae_ft = load_sae_from_checkpoint(ft_path)
        
        # Load probe data and train AUROC probes
        print(f"  Training AUROC probes...")
        X_probe, y_probe = load_probe_data(family, layer)
        probe_base = train_auroc_probe(sae_base, X_probe, y_probe)
        probe_ft = train_auroc_probe(sae_ft, X_probe, y_probe)
        
        # Free probe data from GPU
        del X_probe
        torch.cuda.empty_cache()
        
        # Evaluate each dataset
        for dataset_name in DATASETS:
            texts, labels = ood_cache[dataset_name]
            print(f"\n  Evaluating {dataset_name} ({len(texts)} samples)...")
            
            # Evaluate with batched processing
            metrics = evaluate_dataset_batched(
                model, tokenizer, sae_base, sae_ft,
                texts, labels, layer, probe_base, probe_ft,
                batch_size=8
            )
            
            results = {
                'family': family,
                'layer': layer,
                'dataset': dataset_name,
                **metrics
            }
            all_results.append(results)
            
            # Print summary
            auroc_str = f"{metrics['auroc_ft']:.4f}" if metrics['auroc_ft'] else "N/A"
            print(f"  → L0={metrics['l0_ft']:.1f} MSE={metrics['mse_ft']:.6f} AUROC={auroc_str}")
            
            # Save individual result
            out_file = os.path.join(output_dir, f"{family}_L{layer}_{dataset_name}.json")
            with open(out_file, 'w') as f:
                json.dump(results, f, indent=2)
        
        # Cleanup SAEs
        del sae_base, sae_ft, probe_base, probe_ft
        torch.cuda.empty_cache()
        gc.collect()
    
    # Cleanup model
    del model
    torch.cuda.empty_cache()
    gc.collect()
    
    return all_results


def main():
    parser = argparse.ArgumentParser(description="Optimized OOD Evaluation - Memory Efficient")
    parser.add_argument('--families', type=str, nargs='+', default=['gemma', 'llama'])
    parser.add_argument('--models_dir', type=str, default='./models/final_v2')
    parser.add_argument('--output_dir', type=str, default='./results/ood_eval')
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("="*70)
    print("OOD EVALUATION - MEMORY EFFICIENT (Full Datasets)")
    print("="*70)
    print(f"Families: {args.families}")
    print(f"Datasets: {DATASETS}")
    print("Processing in batches to avoid OOM")
    
    all_results = []
    
    for family in args.families:
        results = evaluate_family(family, args.models_dir, args.output_dir)
        all_results.extend(results)
    
    # Save summary
    import pandas as pd
    df = pd.DataFrame(all_results)
    summary_path = os.path.join(args.output_dir, "summary.csv")
    df.to_csv(summary_path, index=False)
    
    print(f"\n{'='*70}")
    print(f"COMPLETED! {len(all_results)} evaluations")
    print(f"Summary: {summary_path}")
    print(f"{'='*70}")
    
    print("\nMean metrics by family:")
    print(df.groupby('family')[['l0_ft', 'mse_ft', 'auroc_ft']].mean())


if __name__ == "__main__":
    main()
