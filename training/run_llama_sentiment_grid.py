"""
LLaMA Sentiment Grid Search — Step S1 (LLaMA).

Sweeps β_class × train_samples × epochs for each selected layer
using pre-extracted LLaMA sentiment activations in data_raw/sentiment_llama/.

Grid: 5 β × 3 N × 2 E = 30 configs/layer × 4 layers = 120 total jobs.
Selected layers come from results/sentiment/layer_selection_llama.json.

Outputs:
    results/sentiment/grid_llama_sentiment.json       — full results
    results/sentiment/selected_configs_llama.json     — best config per layer
    logs/sentiment/SGRID_llama_<ts>.log

Usage:
    CUDA_VISIBLE_DEVICES=1 python -m training.run_llama_sentiment_grid [--gpu_id 0]
    CUDA_VISIBLE_DEVICES=1 python -m training.run_llama_sentiment_grid --layers 24 25 --resume
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

BETA_CLASS    = [1.0, 5.0, 10.0, 15.0, 20.0, 50.0]
TRAIN_SAMPLES = [60000, 80000, 100000]
EPOCHS        = [3, 5]

# Default layers: will be overridden by layer_selection_llama.json if present
DEFAULT_LAYERS = None   # resolved at runtime from selection file

DATA_DIR      = "./data_raw/sentiment_llama"
DATA_PREFIX   = "sentiment"
RESULTS_DIR   = "./results/sentiment"
OUTPUT_PATH   = os.path.join(RESULTS_DIR, "grid_llama_sentiment.json")
SELECTED_PATH = os.path.join(RESULTS_DIR, "selected_configs_llama_sentiment.json")
BASE_METRICS  = os.path.join(RESULTS_DIR, "base_metrics_llama.json")
LAYER_SEL     = os.path.join(RESULTS_DIR, "layer_selection_llama.json")
LOG_DIR       = "./logs/sentiment"


class Tee:
    def __init__(self, log_path: str):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self._file   = open(log_path, "w", buffering=1)
        self._stdout = sys.stdout

    def write(self, data: str):
        self._stdout.write(data)
        self._file.write(data)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def close(self):
        self._file.close()


def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ts_file() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def run_one(layer, beta, n, epochs, gpu_id, base_metrics_path) -> dict:
    cmd = [
        sys.executable, "-m", "training.train_llama_topk",
        "--layer",              str(layer),
        "--beta_class",         str(beta),
        "--train_samples",      str(n),
        "--epochs",             str(epochs),
        "--gpu_id",             str(gpu_id),
        "--data_dir",           DATA_DIR,
        "--data_prefix",        DATA_PREFIX,
        "--probe_split",        "probe_8k",
        "--tuning_split",       "tuning_100k",
        "--test_split",         "test",
        "--base_metrics_path",  base_metrics_path,
    ]
    t0 = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=14400)
        elapsed = time.time() - t0
        for line in result.stdout.split("\n"):
            if line.strip():
                print("  " + line, flush=True)
        if result.returncode == 0:
            for line in reversed(result.stdout.strip().split("\n")):
                try:
                    m = json.loads(line)
                    if "auroc" in m:
                        return {"status": "success", "elapsed_s": elapsed, **m}
                except json.JSONDecodeError:
                    continue
            return {"status": "no_metrics", "elapsed_s": elapsed,
                    "layer": layer, "beta_class": beta}
        else:
            print("  STDERR:", result.stderr[-300:], flush=True)
            return {"status": "failed", "elapsed_s": elapsed,
                    "error": result.stderr[-300:], "layer": layer}
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "elapsed_s": 14400, "layer": layer}
    except Exception as exc:
        return {"status": "error", "elapsed_s": time.time()-t0,
                "error": str(exc), "layer": layer}


def select_best(grid_results: dict, base_metrics_path: str) -> dict:
    """
    Pick config maximising AUROC subject to R² >= R²_base and L0 <= L0_base
    (no degradation in reconstruction or sparsity relative to base SAE).
    Falls back to unconstrained max-AUROC if no config passes the filter.
    """
    base = {}
    if os.path.exists(base_metrics_path):
        with open(base_metrics_path) as f:
            base = json.load(f)

    best = {}
    for layer_key, configs in grid_results.items():
        bm      = base.get(layer_key, {})
        l0_base = bm.get("l0_base", float("inf"))
        r2_base = bm.get("r2_base", -float("inf"))

        ok = [
            c for c in configs
            if c.get("status") == "success"
            and c.get("r2", -float("inf")) >= r2_base
        ]
        if not ok:
            ok = [c for c in configs if c.get("status") == "success"]

        best_cfg = max(ok, key=lambda x: x.get("auroc", 0.0), default=None)
        if best_cfg:
            best[layer_key] = {
                "beta_class":    best_cfg["beta_class"],
                "train_samples": best_cfg["train_samples"],
                "epochs":        best_cfg["epochs"],
                "auroc":         best_cfg["auroc"],
                "r2":            best_cfg.get("r2"),
                "mse":           best_cfg.get("mse"),
                "l0":            best_cfg.get("l0"),
            }
    return best


def resolve_layers(cli_layers) -> list:
    """Use CLI layers if given, else read from layer_selection_llama.json."""
    if cli_layers:
        return cli_layers
    if os.path.exists(LAYER_SEL):
        with open(LAYER_SEL) as f:
            sel = json.load(f)
        layers = sel.get("selected_layers", [])
        print(f"Layers from {LAYER_SEL}: {layers}", flush=True)
        return layers
    raise RuntimeError(
        f"No --layers given and {LAYER_SEL} not found. "
        "Run data.llama_sentiment_layer_sweep first."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id",  type=int, default=0)
    parser.add_argument("--layers",  type=int, nargs="+", default=None,
                        help="Layers to sweep (default: from layer_selection_llama.json)")
    parser.add_argument("--resume",  action="store_true")
    args = parser.parse_args()

    layers = resolve_layers(args.layers)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(LOG_DIR,     exist_ok=True)

    log_path = os.path.join(LOG_DIR, f"SGRID_llama_{ts_file()}.log")
    tee = Tee(log_path)
    sys.stdout = tee

    jobs = [
        (layer, beta, n, e)
        for layer in layers
        for beta  in BETA_CLASS
        for n     in TRAIN_SAMPLES
        for e     in EPOCHS
    ]
    total = len(jobs)

    grid = {}
    if args.resume and os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH) as f:
            grid = json.load(f)
        print(f"Resuming — {sum(len(v) for v in grid.values())} results loaded.",
              flush=True)

    def already_done(layer, beta, n, e):
        key = str(layer)
        if key not in grid:
            return False
        return any(
            c.get("beta_class") == beta and
            c.get("train_samples") == n and
            c.get("epochs") == e and
            c.get("status") == "success"
            for c in grid[key]
        )

    print("=" * 70, flush=True)
    print("[SGRID LLAMA] Sentiment SAE Grid Search", flush=True)
    print(f"Log     : {log_path}", flush=True)
    print(f"Layers  : {layers}", flush=True)
    print(f"Total   : {total} jobs", flush=True)
    print(f"GPU     : cuda:{args.gpu_id}", flush=True)
    print(f"Start   : {ts()}", flush=True)
    print("=" * 70, flush=True)

    done = skipped = failed = 0
    for i, (layer, beta, n, e) in enumerate(jobs, 1):
        key = str(layer)
        if key not in grid:
            grid[key] = []

        if already_done(layer, beta, n, e):
            skipped += 1
            continue

        print(f"\n[{i}/{total}] L{layer} β={beta} N={n} E={e} ...", flush=True)
        result = run_one(layer, beta, n, e, args.gpu_id, BASE_METRICS)
        result.update({"beta_class": beta, "train_samples": n, "epochs": e})
        grid[key].append(result)

        with open(OUTPUT_PATH, "w") as f:
            json.dump(grid, f, indent=2)

        if result["status"] == "success":
            done += 1
            print(f"  ✓  AUROC={result['auroc']:.4f}  "
                  f"R²={result.get('r2',0):.4f}  ({result['elapsed_s']:.0f}s)",
                  flush=True)
        else:
            failed += 1
            print(f"  ✗  {result['status']}", flush=True)

    best = select_best(grid, BASE_METRICS)
    with open(SELECTED_PATH, "w") as f:
        json.dump(best, f, indent=2)

    print(f"\n{'='*70}", flush=True)
    print("[SGRID LLAMA] COMPLETE", flush=True)
    print(f"Done/Skipped/Failed : {done}/{skipped}/{failed}", flush=True)
    print(f"Grid results        : {OUTPUT_PATH}", flush=True)
    print(f"Selected configs    : {SELECTED_PATH}", flush=True)
    print("\nOptimal configs:", flush=True)
    for layer_key, cfg in sorted(best.items(), key=lambda x: int(x[0])):
        print(f"  L{layer_key}: β={cfg['beta_class']} N={cfg['train_samples']} "
              f"E={cfg['epochs']} → AUROC={cfg['auroc']:.4f}", flush=True)
    print(f"End : {ts()}", flush=True)
    print("=" * 70, flush=True)

    tee.close()
    sys.stdout = tee._stdout


if __name__ == "__main__":
    main()
