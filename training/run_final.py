"""
Final Training Script - Train selected configurations and save models.
Uses the optimal hyperparameters selected from grid search V2.
"""
import subprocess
import os
import json
import time
import sys
from datetime import datetime

# Selected configurations
FINAL_CONFIGS = [
    # Gemma
    {'family': 'gemma', 'layer': 13, 'beta_class': 1.0, 'train_samples': 100000, 'epochs': 5},
    {'family': 'gemma', 'layer': 16, 'beta_class': 1.0, 'train_samples': 100000, 'epochs': 5},
    {'family': 'gemma', 'layer': 24, 'beta_class': 50.0, 'train_samples': 100000, 'epochs': 5},
    {'family': 'gemma', 'layer': 25, 'beta_class': 10.0, 'train_samples': 100000, 'epochs': 5},
    # Llama
    {'family': 'llama', 'layer': 16, 'beta_class': 1.0, 'train_samples': 100000, 'epochs': 3},
    {'family': 'llama', 'layer': 17, 'beta_class': 1.0, 'train_samples': 100000, 'epochs': 5},
    {'family': 'llama', 'layer': 18, 'beta_class': 1.0, 'train_samples': 100000, 'epochs': 5},
    {'family': 'llama', 'layer': 19, 'beta_class': 1.0, 'train_samples': 100000, 'epochs': 5},
]

SCRIPTS = {
    'gemma': 'src.gemma_pilot.train_gemma_grid',
    'llama': 'src.llama_pilot.train_llama_grid'
}


def run_training(config: dict, output_dir: str):
    """Run training for a single configuration and save the model."""
    
    family = config['family']
    layer = config['layer']
    script = SCRIPTS[family]
    
    cmd = [
        'python', '-m', script,
        '--layer', str(layer),
        '--beta_class', str(config['beta_class']),
        '--train_samples', str(config['train_samples']),
        '--epochs', str(config['epochs']),
        '--l1_forcing', '0.0',
        '--results_dir', output_dir,
        '--base_aurocs_path', './results/base_aurocs.json',
        # NO --no_save_model flag -> will save model
    ]
    
    print(f"\n{'='*70}", flush=True)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] TRAINING: {family.upper()} Layer {layer}", flush=True)
    print(f"Config: β={config['beta_class']}, N={config['train_samples']}, E={config['epochs']}", flush=True)
    print(f"Command: {' '.join(cmd)}", flush=True)
    print(f"{'='*70}", flush=True)
    
    start_time = time.time()
    
    # Run with output streaming
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    
    metrics = None
    for line in process.stdout:
        print(line, end='', flush=True)
        # Try to parse JSON metrics
        try:
            m = json.loads(line.strip())
            if 'l0' in m:
                metrics = m
        except json.JSONDecodeError:
            pass
    
    returncode = process.wait()
    elapsed = time.time() - start_time
    
    if returncode == 0 and metrics:
        print(f"\n✅ Success in {elapsed:.0f}s", flush=True)
        print(f"   L0: {metrics['l0']:.1f} | R²: {metrics['r2']:.4f} | AUROC_ft: {metrics['auroc_ft_sparse']:.4f}", flush=True)
        return {'status': 'success', 'metrics': metrics, 'time': elapsed}
    else:
        print(f"\n❌ Failed after {elapsed:.0f}s (returncode={returncode})", flush=True)
        return {'status': 'failed', 'time': elapsed}


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Final SAE training with model saving")
    parser.add_argument('--output_dir', default='./models/final_v2', help='Directory to save models')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Verify base AUROCs exist
    if not os.path.exists('./results/base_aurocs.json'):
        print("ERROR: base_aurocs.json not found!", flush=True)
        sys.exit(1)
    
    print("=" * 70, flush=True)
    print(f"FINAL SAE TRAINING - {len(FINAL_CONFIGS)} configurations", flush=True)
    print(f"Output directory: {args.output_dir}", flush=True)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"Seed: 42 (for reproducibility)", flush=True)
    print("=" * 70, flush=True)
    
    results = []
    for i, config in enumerate(FINAL_CONFIGS):
        print(f"\n[{i+1}/{len(FINAL_CONFIGS)}]", flush=True)
        result = run_training(config, args.output_dir)
        results.append({**config, **result})
    
    # Save summary
    summary_file = os.path.join(args.output_dir, 'training_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}", flush=True)
    print("TRAINING COMPLETE", flush=True)
    print(f"{'='*70}", flush=True)
    
    success = sum(1 for r in results if r['status'] == 'success')
    print(f"Success: {success}/{len(results)}", flush=True)
    print(f"Summary saved to: {summary_file}", flush=True)
    print(f"Models saved to: {args.output_dir}/", flush=True)


if __name__ == "__main__":
    main()
