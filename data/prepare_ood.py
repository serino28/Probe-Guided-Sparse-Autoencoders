#!/usr/bin/env python3
"""
Pre-compute HateCheck multilingual activations for auto-interpretability.

Usage:
    python prepare_hatecheck_activations.py --family gemma
    python prepare_hatecheck_activations.py --family llama

Saves to: data/{family}/hatecheck_{lang}_L{layer}.pt
"""
import torch
import os
import sys
import argparse
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import gc
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32

# Configuration - matches ood_eval_optimized.py
CONFIGS = {
    'gemma': {
        'model_name': 'google/gemma-2-2b',
        'layers': [13, 16, 24, 25],
    },
    'llama': {
        'model_name': 'meta-llama/Llama-3.1-8B',
        'layers': [16, 17, 18, 19],
    }
}

HATECHECK_DATASETS = {
    'en': 'Paul/hatecheck',
    'es': 'Paul/hatecheck-spanish',
    'it': 'Paul/hatecheck-italian',
    'fr': 'Paul/hatecheck-french'
}


def log(msg, level="INFO"):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] [{level}] {msg}", flush=True)


def load_hatecheck_dataset(lang: str):
    """Load HateCheck dataset for specified language."""
    log(f"[STEP] Loading HateCheck-{lang.upper()} from HuggingFace...")
    dataset = load_dataset(HATECHECK_DATASETS[lang], split="test")
    
    texts = [ex['test_case'] for ex in dataset]
    labels = np.array([1 if ex.get('label_gold', 'hateful') == 'hateful' else 0 
                       for ex in dataset])
    
    log(f"  Loaded {len(texts)} examples, {labels.sum()} hateful, {len(labels) - labels.sum()} non-hateful")
    return texts, labels


def extract_activations(model, tokenizer, texts: list, layer: int, family: str):
    """Extract activations for all texts at specified layer."""
    all_activations = []
    
    log(f"[STEP] Extracting activations for layer {layer}...")
    
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc=f"L{layer}", ncols=80):
        batch_texts = texts[i:i+BATCH_SIZE]
        
        inputs = tokenizer(batch_texts, return_tensors="pt", truncation=True,
                          max_length=128, padding=True)
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        
        activations = []
        def hook_fn(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            activations.append(hidden[:, -1, :].detach().cpu())
        
        # Register hook based on model architecture
        if family == 'gemma':
            hook = model.model.layers[layer].register_forward_hook(hook_fn)
        else:  # llama
            hook = model.model.layers[layer].register_forward_hook(hook_fn)
        
        with torch.no_grad():
            model(**inputs)
        
        hook.remove()
        all_activations.append(activations[0])
        
        # Clear GPU memory periodically
        if i % (BATCH_SIZE * 10) == 0:
            torch.cuda.empty_cache()
    
    return torch.cat(all_activations, dim=0)


def main():
    parser = argparse.ArgumentParser(description="Pre-compute HateCheck activations")
    parser.add_argument('--family', type=str, required=True, choices=['gemma', 'llama'])
    parser.add_argument('--output_dir', type=str, default='./data')
    args = parser.parse_args()
    
    config = CONFIGS[args.family]
    
    log("=" * 60)
    log(f"PRE-COMPUTING HATECHECK ACTIVATIONS: {args.family.upper()}")
    log("=" * 60)
    log(f"  Model: {config['model_name']}")
    log(f"  Layers: {config['layers']}")
    log(f"  Languages: {list(HATECHECK_DATASETS.keys())}")
    log(f"  Device: {DEVICE}")
    
    # Create output directory
    output_dir = os.path.join(args.output_dir, args.family)
    os.makedirs(output_dir, exist_ok=True)
    log(f"  Output: {output_dir}")
    
    # Load model and tokenizer
    log(f"\n[STEP] Loading model {config['model_name']}...")
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'], local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        config['model_name'],
        torch_dtype=torch.float16,
        device_map="auto",
        local_files_only=True
    )
    model.eval()
    log(f"  Model loaded successfully")
    
    # Process each language
    for lang in HATECHECK_DATASETS.keys():
        log(f"\n{'='*60}")
        log(f"PROCESSING LANGUAGE: {lang.upper()}")
        log(f"{'='*60}")
        
        # Load dataset
        texts, labels = load_hatecheck_dataset(lang)
        
        # Extract activations for each layer
        for layer in config['layers']:
            output_file = os.path.join(output_dir, f"hatecheck_{lang}_L{layer}.pt")
            
            # Skip if already exists
            if os.path.exists(output_file):
                log(f"  [SKIP] {output_file} already exists")
                continue
            
            activations = extract_activations(model, tokenizer, texts, layer, args.family)
            
            # Save
            torch.save({
                'activations': activations.to(torch.float16),
                'labels': torch.tensor(labels, dtype=torch.long),
                'texts': texts,
                'language': lang,
                'layer': layer,
                'family': args.family
            }, output_file)
            
            log(f"  [SAVED] {output_file}")
            log(f"    Shape: {activations.shape}")
            
            # Clear memory
            del activations
            torch.cuda.empty_cache()
            gc.collect()
    
    log(f"\n{'='*60}")
    log("HATECHECK ACTIVATION EXTRACTION COMPLETE")
    log(f"{'='*60}")
    
    # Summary
    log("\nSaved files:")
    for lang in HATECHECK_DATASETS.keys():
        for layer in config['layers']:
            fpath = os.path.join(output_dir, f"hatecheck_{lang}_L{layer}.pt")
            if os.path.exists(fpath):
                size_mb = os.path.getsize(fpath) / 1024 / 1024
                log(f"  ✓ hatecheck_{lang}_L{layer}.pt ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
