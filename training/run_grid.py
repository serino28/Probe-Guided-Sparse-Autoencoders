"""
Grid Search V2 - Optimized Runner
- Only Gemma and Llama (no GPT-2)
- β_distill = 0 fixed
- Reduced grid: 6 β_class × 3 N × 2 epochs = 36 configs/layer
- Uses pre-computed base AUROCs
"""
import subprocess
import os
import json
import time
import csv
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

# Grid configuration
BETA_CLASS = [1, 5, 10, 15, 20, 50]
TRAIN_SAMPLES = [60000, 80000, 100000]
EPOCHS = [3, 5]

LAYERS = {
    'gemma': [13, 16, 24, 25],
    'llama': [16, 17, 18, 19]
}

SCRIPTS = {
    'gemma': 'src.gemma_pilot.train_gemma_grid',
    'llama': 'src.llama_pilot.train_llama_grid'
}


def run_single_job(family: str, layer: int, beta_class: float, 
                   train_samples: int, epochs: int, gpu_id: int = 0,
                   results_dir: str = './results/grid_search_v2',
                   base_aurocs_path: str = './results/base_aurocs.json'):
    """Run a single training job."""
    
    script = SCRIPTS[family]
    l1_param = 'l1_forcing' if family in ['gemma', 'llama'] else 'l1_coeff'
    
    cmd = [
        'python', '-m', script,
        '--layer', str(layer),
        '--beta_class', str(beta_class),
        '--train_samples', str(train_samples),
        '--epochs', str(epochs),
        f'--{l1_param}', '0.0',
        '--gpu_id', str(gpu_id),
        '--results_dir', results_dir,
        '--base_aurocs_path', base_aurocs_path,
        '--no_save_model'
    ]
    
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=7200,  # 2 hour timeout
            env=env
        )
        elapsed = time.time() - start_time
        
        if result.returncode == 0:
            # Parse JSON from output
            lines = result.stdout.strip().split('\n')
            for line in reversed(lines):
                try:
                    metrics = json.loads(line)
                    if 'l0' in metrics:
                        return {
                            'family': family,
                            'layer': layer,
                            'beta_class': beta_class,
                            'train_samples': train_samples,
                            'epochs': epochs,
                            'status': 'success',
                            'train_time_sec': elapsed,
                            **metrics
                        }
                except json.JSONDecodeError:
                    continue
            
            return {
                'family': family,
                'layer': layer,
                'beta_class': beta_class,
                'train_samples': train_samples,
                'epochs': epochs,
                'status': 'no_metrics',
                'train_time_sec': elapsed,
                'error': 'No JSON metrics found in output'
            }
        else:
            return {
                'family': family,
                'layer': layer,
                'beta_class': beta_class,
                'train_samples': train_samples,
                'epochs': epochs,
                'status': 'failed',
                'train_time_sec': elapsed,
                'error': result.stderr[:500]
            }
            
    except subprocess.TimeoutExpired:
        return {
            'family': family,
            'layer': layer,
            'beta_class': beta_class,
            'train_samples': train_samples,
            'epochs': epochs,
            'status': 'timeout',
            'train_time_sec': 7200,
            'error': 'Job exceeded 2 hour timeout'
        }
    except Exception as e:
        return {
            'family': family,
            'layer': layer,
            'beta_class': beta_class,
            'train_samples': train_samples,
            'epochs': epochs,
            'status': 'error',
            'train_time_sec': time.time() - start_time,
            'error': str(e)
        }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Grid Search V2 Runner")
    parser.add_argument('--family', type=str, choices=['gemma', 'llama', 'all'], 
                       default='all', help='Which model family to run')
    parser.add_argument('--num_gpus', type=int, default=4, 
                       help='Number of GPUs to use for parallelization')
    parser.add_argument('--resume', action='store_true',
                       help='Resume from existing results')
    parser.add_argument('--results_dir', type=str, default='./results/grid_search_v2',
                       help='Directory for results')
    parser.add_argument('--base_aurocs_path', type=str, default='./results/base_aurocs.json',
                       help='Path to pre-computed base AUROCs')
    
    args = parser.parse_args()
    
    os.makedirs(args.results_dir, exist_ok=True)
    
    # Verify base AUROCs exist
    if not os.path.exists(args.base_aurocs_path):
        print(f"ERROR: Base AUROCs not found at {args.base_aurocs_path}")
        print("Run precompute_base_aurocs.py first!")
        return
    
    # Generate all jobs
    families = ['gemma', 'llama'] if args.family == 'all' else [args.family]
    
    jobs = []
    for family in families:
        for layer in LAYERS[family]:
            for bc in BETA_CLASS:
                for ns in TRAIN_SAMPLES:
                    for ep in EPOCHS:
                        jobs.append({
                            'family': family,
                            'layer': layer,
                            'beta_class': bc,
                            'train_samples': ns,
                            'epochs': ep
                        })
    
    # Load existing results if resuming
    completed_keys = set()
    if args.resume:
        for family in families:
            csv_path = os.path.join(args.results_dir, f'{family}_grid_results.csv')
            if os.path.exists(csv_path):
                with open(csv_path, 'r') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        if row['status'] == 'success':
                            key = (row['family'], int(row['layer']), 
                                  float(row['beta_class']), int(row['train_samples']),
                                  int(row['epochs']))
                            completed_keys.add(key)
        
        # Filter out completed jobs
        jobs = [j for j in jobs if (j['family'], j['layer'], j['beta_class'], 
                                    j['train_samples'], j['epochs']) not in completed_keys]
    
    print("=" * 70)
    print(f"GRID SEARCH V2 - {len(jobs)} jobs")
    print(f"Families: {families}")
    print(f"GPUs: {args.num_gpus}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70, flush=True)
    
    if len(jobs) == 0:
        print("All jobs already completed!")
        return
    
    # Group jobs by layer for efficient scheduling
    layer_jobs = {}
    for job in jobs:
        key = (job['family'], job['layer'])
        if key not in layer_jobs:
            layer_jobs[key] = []
        layer_jobs[key].append(job)
    
    # Open CSV files for writing
    csv_files = {}
    csv_writers = {}
    for family in families:
        csv_path = os.path.join(args.results_dir, f'{family}_grid_results.csv')
        mode = 'a' if args.resume and os.path.exists(csv_path) else 'w'
        csv_files[family] = open(csv_path, mode, newline='')
        fieldnames = ['family', 'layer', 'beta_class', 'train_samples', 'epochs',
                     'status', 'train_time_sec', 'l0', 'r2', 
                     'auroc_dense', 'auroc_base_sparse', 'auroc_ft_sparse', 'error']
        csv_writers[family] = csv.DictWriter(csv_files[family], fieldnames=fieldnames)
        if mode == 'w':
            csv_writers[family].writeheader()
    
    completed = 0
    success = 0
    
    # Process each layer sequentially, jobs within layer in parallel
    for (family, layer), layer_job_list in layer_jobs.items():
        print(f"\n{'='*70}")
        print(f"Processing {family.upper()} Layer {layer} - {len(layer_job_list)} configs")
        print(f"{'='*70}", flush=True)
        
        with ProcessPoolExecutor(max_workers=args.num_gpus) as executor:
            futures = {}
            
            for i, job in enumerate(layer_job_list):
                gpu_id = i % args.num_gpus
                future = executor.submit(
                    run_single_job,
                    job['family'],
                    job['layer'],
                    job['beta_class'],
                    job['train_samples'],
                    job['epochs'],
                    gpu_id,
                    args.results_dir,
                    args.base_aurocs_path
                )
                futures[future] = job
            
            for future in as_completed(futures):
                job = futures[future]
                result = future.result()
                
                completed += 1
                if result['status'] == 'success':
                    success += 1
                    print(f"[{completed}/{len(jobs)}] ✅ {result['family']} L{result['layer']} "
                          f"β={result['beta_class']} N={result['train_samples']//1000}k E={result['epochs']} "
                          f"| L0={result.get('l0', 0):.1f} R²={result.get('r2', 0):.4f} "
                          f"AUROC_ft={result.get('auroc_ft_sparse', 0):.4f} "
                          f"({result['train_time_sec']:.0f}s)", flush=True)
                else:
                    print(f"[{completed}/{len(jobs)}] ❌ {result['family']} L{result['layer']} "
                          f"β={result['beta_class']} N={result['train_samples']//1000}k E={result['epochs']} "
                          f"| {result['status']}: {result.get('error', '')[:100]}", flush=True)
                
                # Write to CSV
                csv_writers[result['family']].writerow(result)
                csv_files[result['family']].flush()
    
    # Close CSV files
    for f in csv_files.values():
        f.close()
    
    print(f"\n{'='*70}")
    print("COMPLETE")
    print(f"Success: {success}/{completed}")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
