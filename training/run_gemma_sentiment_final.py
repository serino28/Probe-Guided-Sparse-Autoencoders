"""
Gemma Sentiment Final Training.

Reads `results/sentiment/selected_configs_gemma.json`, then for each layer:
  - ProbeSAE: train with optimal (beta, N, E) — skip if checkpoint exists
  - β=0: train with N=100k, E=5 — skip if checkpoint exists

Data:    data_raw/sentiment_gemma/  (prefix=sentiment, test_split=test)
Trainer: training.train_gemma_jumprelu

Checkpoint naming:
    models/sentiment/gemma/gemma_L{layer}_B{beta}_N{samples}_E{epochs}.pt

Manifest: results/sentiment/final_checkpoints_gemma.json
Log:      logs/sentiment/SFINAL_gemma_<ts>.log

Usage:
    CUDA_VISIBLE_DEVICES=0 python -m training.run_gemma_sentiment_final [--gpu_id 0]
    CUDA_VISIBLE_DEVICES=0 python -m training.run_gemma_sentiment_final --layers 22 23 --force
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

LAYERS       = [22, 23, 24, 25]
MODELS_DIR   = "./models/sentiment/gemma"
RESULTS_DIR  = "./results/sentiment"
SELECTED_CFG = os.path.join(RESULTS_DIR, "selected_configs_gemma.json")
MANIFEST     = os.path.join(RESULTS_DIR, "final_checkpoints_gemma.json")
LOG_DIR      = "./logs/sentiment"

DATA_DIR     = "./data_raw/sentiment_gemma"
DATA_PREFIX  = "sentiment"
BASE_METRICS = os.path.join(RESULTS_DIR, "base_metrics_gemma.json")

B0_EPOCHS  = 5
B0_SAMPLES = 100000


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


def ckpt_name(layer: int, beta: float, n: int, epochs: int) -> str:
    return f"gemma_L{layer}_B{beta}_N{n}_E{epochs}.pt"


def find_existing_ckpt(layer: int, beta: float, n: int, epochs: int) -> str | None:
    path = os.path.join(MODELS_DIR, ckpt_name(layer, beta, n, epochs))
    return path if os.path.exists(path) else None


def train_layer(layer: int, beta: float, n: int, epochs: int,
                ckpt_path: str, gpu_id: int) -> dict:
    cmd = [
        sys.executable, "-m", "training.train_gemma_jumprelu",
        "--layer",              str(layer),
        "--beta_class",         str(beta),
        "--train_samples",      str(n),
        "--epochs",             str(epochs),
        "--gpu_id",             str(gpu_id),
        "--ckpt_path",          ckpt_path,
        "--data_dir",           DATA_DIR,
        "--data_prefix",        DATA_PREFIX,
        "--probe_split",        "probe_8k",
        "--tuning_split",       "tuning_100k",
        "--test_split",         "test",
        "--domain",             "sentiment",
        "--base_metrics_path",  BASE_METRICS,
    ]
    t0 = time.time()
    print(f"\n    cmd: {' '.join(cmd)}", flush=True)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=18000)
        elapsed = time.time() - t0
        for line in result.stdout.split("\n"):
            if line.strip():
                print("  " + line, flush=True)
        if result.returncode == 0:
            for line in reversed(result.stdout.strip().split("\n")):
                try:
                    m = json.loads(line)
                    if "auroc" in m:
                        return {"status": "success", "train_time_sec": elapsed,
                                "ckpt_path": ckpt_path, **m}
                except json.JSONDecodeError:
                    continue
            return {"status": "no_metrics", "train_time_sec": elapsed,
                    "ckpt_path": ckpt_path, "layer": layer, "beta": beta}
        else:
            print("  STDERR:", result.stderr[-400:], flush=True)
            return {"status": "failed", "train_time_sec": elapsed,
                    "error": result.stderr[-400:], "layer": layer, "beta": beta}
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "train_time_sec": 18000, "layer": layer}
    except Exception as exc:
        return {"status": "error", "train_time_sec": time.time()-t0,
                "error": str(exc), "layer": layer}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    parser.add_argument("--force",  action="store_true",
                        help="Retrain even if checkpoint exists")
    args = parser.parse_args()

    log_path = os.path.join(LOG_DIR, f"SFINAL_gemma_{ts_file()}.log")
    tee = Tee(log_path)
    sys.stdout = tee

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 70, flush=True)
    print("[SFINAL GEMMA] Gemma Sentiment Final Training", flush=True)
    print(f"Log     : {log_path}", flush=True)
    print(f"Layers  : {args.layers}", flush=True)
    print(f"GPU     : cuda:{args.gpu_id}", flush=True)
    print(f"Start   : {ts()}", flush=True)
    print("=" * 70, flush=True)

    if not os.path.exists(SELECTED_CFG):
        print(f"ERROR: {SELECTED_CFG} not found. Run grid search first.", flush=True)
        tee.close()
        sys.exit(1)
    with open(SELECTED_CFG) as f:
        selected = json.load(f)

    manifest = {}
    success = 0
    total   = 0

    for layer in args.layers:
        key     = str(layer)
        cfg     = selected.get(key, {})
        beta_ft = float(cfg.get("beta_class", 1.0))
        n_ft    = int(cfg.get("train_samples", 100000))
        e_ft    = int(cfg.get("epochs", 5))

        print(f"\n[Layer {layer}]", flush=True)
        print(f"  Optimal: β={beta_ft} N={n_ft} E={e_ft}", flush=True)
        manifest[key] = {}

        # ---- ProbeSAE (ft) ----
        total += 1
        ft_ckpt = find_existing_ckpt(layer, beta_ft, n_ft, e_ft)
        if ft_ckpt and not args.force:
            print(f"  ProbeSAE: reusing {ft_ckpt}", flush=True)
            manifest[key]["ft"] = {
                "status": "skipped", "ckpt_path": ft_ckpt,
                "beta": beta_ft, "n": n_ft, "epochs": e_ft,
            }
            success += 1
        else:
            ckpt_path = os.path.join(MODELS_DIR, ckpt_name(layer, beta_ft, n_ft, e_ft))
            print(f"  ProbeSAE: training → {ckpt_path}", flush=True)
            res = train_layer(layer, beta_ft, n_ft, e_ft, ckpt_path, args.gpu_id)
            manifest[key]["ft"] = {**res, "beta": beta_ft, "n": n_ft, "epochs": e_ft}
            if res["status"] == "success":
                success += 1
                print(f"  ✓ ProbeSAE AUROC={res['auroc']:.4f}", flush=True)
            else:
                print(f"  ✗ ProbeSAE failed: {res.get('status')}", flush=True)

        # ---- β=0 ----
        total += 1
        b0_ckpt = find_existing_ckpt(layer, 0.0, B0_SAMPLES, B0_EPOCHS)
        if b0_ckpt and not args.force:
            print(f"  β=0: reusing {b0_ckpt}", flush=True)
            manifest[key]["b0"] = {
                "status": "skipped", "ckpt_path": b0_ckpt,
                "beta": 0.0, "n": B0_SAMPLES, "epochs": B0_EPOCHS,
            }
            success += 1
        else:
            ckpt_path = os.path.join(MODELS_DIR,
                                     ckpt_name(layer, 0.0, B0_SAMPLES, B0_EPOCHS))
            print(f"  β=0: training → {ckpt_path}", flush=True)
            res = train_layer(layer, 0.0, B0_SAMPLES, B0_EPOCHS, ckpt_path, args.gpu_id)
            manifest[key]["b0"] = {**res, "beta": 0.0, "n": B0_SAMPLES, "epochs": B0_EPOCHS}
            if res["status"] == "success":
                success += 1
                print(f"  ✓ β=0 AUROC={res['auroc']:.4f}", flush=True)
            else:
                print(f"  ✗ β=0 failed: {res.get('status')}", flush=True)

        # Base SAE: record path only
        base_ckpt = f"./sae_checkpoints/gemma_2b_L{layer}/sae.pt"
        manifest[key]["base"] = {
            "status": "base", "ckpt_path": base_ckpt,
            "beta": 0.0, "n": 0, "epochs": 0,
        }

    manifest_payload = {
        "metadata": {
            "model":        "gemma",
            "domain":       "sentiment",
            "completed_at": ts(),
            "layers":       args.layers,
        },
        "checkpoints": manifest,
    }
    with open(MANIFEST, "w") as f:
        json.dump(manifest_payload, f, indent=2)

    print(f"\n{'='*70}", flush=True)
    print("[SFINAL GEMMA] COMPLETE", flush=True)
    print(f"Success : {success}/{total} checkpoints", flush=True)
    print(f"Manifest: {MANIFEST}", flush=True)
    print(f"Log     : {log_path}", flush=True)
    print(f"End     : {ts()}", flush=True)
    print("=" * 70, flush=True)

    tee.close()
    sys.stdout = tee._stdout


if __name__ == "__main__":
    main()
