"""
Step 2 — LLaMA Toxicity Final Training.

Reads `results/toxicity/selected_configs_llama.json` (produced by Step 1),
then for each layer:
  - ProbeSAE: train with optimal (beta, N, E) — skip if existing N100k/E3/B1.0 checkpoint
              matches the optimal config
  - β=0: train with optimal (N, E) but beta=0 — skip if existing B0.0 checkpoint found

Saved checkpoints follow the new naming:
    models/toxicity/llama/llama_L{layer}_B{beta}_N{samples}_E{epochs}.pt

Writes a manifest: results/toxicity/final_checkpoints_llama.json
Logs to:  logs/step2/STEP2_llama_final_training_<ts>.log

Usage:
    python -m training.run_step2 [--gpu_id 1] [--force] [--layers 16 17 18 19]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

LAYERS       = [16, 17, 18, 19]
MODELS_DIR   = "./models/toxicity/llama"
RESULTS_DIR  = "./results/toxicity"
SELECTED_CFG = os.path.join(RESULTS_DIR, "selected_configs_llama.json")
MANIFEST     = os.path.join(RESULTS_DIR, "final_checkpoints_llama.json")
LOG_DIR      = "./logs/step2"

# Default B0 training matches existing N=100k / E=3 convention
B0_EPOCHS    = 3
B0_SAMPLES   = 100000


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
    return f"llama_L{layer}_B{beta}_N{n}_E{epochs}.pt"


def ckpt_name_old(layer: int, beta: float, n: int) -> str:
    """Old-style filename without _E suffix."""
    return f"llama_L{layer}_B{beta}_N{n}.pt"


def find_existing_ckpt(layer: int, beta: float, n: int, epochs: int) -> str | None:
    """
    Return path to an existing checkpoint for (layer, beta, n, epochs),
    or None if not found.  Checks new format first, then old (no _E suffix).
    """
    new_name = ckpt_name(layer, beta, n, epochs)
    old_name = ckpt_name_old(layer, beta, n)
    for name in [new_name, old_name]:
        path = os.path.join(MODELS_DIR, name)
        if os.path.exists(path):
            return path
    return None


def train_layer(layer: int, beta: float, n: int, epochs: int,
                ckpt_path: str, gpu_id: int) -> dict:
    """Train one (layer, beta, n, epochs) cell and save checkpoint."""
    cmd = [
        sys.executable, "-m", "training.train_llama_topk",
        "--layer",         str(layer),
        "--beta_class",    str(beta),
        "--train_samples", str(n),
        "--epochs",        str(epochs),
        "--gpu_id",        str(gpu_id),
        "--ckpt_path",     ckpt_path,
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
    parser.add_argument("--gpu_id", type=int, default=1)
    parser.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    parser.add_argument("--force",  action="store_true",
                        help="Retrain even if checkpoint exists")
    args = parser.parse_args()

    log_path = os.path.join(LOG_DIR, f"STEP2_llama_final_training_{ts_file()}.log")
    tee = Tee(log_path)
    sys.stdout = tee

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 70, flush=True)
    print("[STEP 2] LLaMA Toxicity Final Training", flush=True)
    print(f"Log     : {log_path}", flush=True)
    print(f"Layers  : {args.layers}", flush=True)
    print(f"GPU     : cuda:{args.gpu_id}", flush=True)
    print(f"Start   : {ts()}", flush=True)
    print("=" * 70, flush=True)

    # ---- Load selected configs ----
    if not os.path.exists(SELECTED_CFG):
        print(f"ERROR: {SELECTED_CFG} not found. Run Step 1 first.", flush=True)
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
        e_ft    = int(cfg.get("epochs", 3))
        n_b0    = B0_SAMPLES
        e_b0    = B0_EPOCHS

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
            new_name = ckpt_name(layer, beta_ft, n_ft, e_ft)
            ckpt_path = os.path.join(MODELS_DIR, new_name)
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
        b0_ckpt = find_existing_ckpt(layer, 0.0, n_b0, e_b0)
        if b0_ckpt and not args.force:
            print(f"  β=0: reusing {b0_ckpt}", flush=True)
            manifest[key]["b0"] = {
                "status": "skipped", "ckpt_path": b0_ckpt,
                "beta": 0.0, "n": n_b0, "epochs": e_b0,
            }
            success += 1
        else:
            new_name = ckpt_name(layer, 0.0, n_b0, e_b0)
            ckpt_path = os.path.join(MODELS_DIR, new_name)
            print(f"  β=0: training → {ckpt_path}", flush=True)
            res = train_layer(layer, 0.0, n_b0, e_b0, ckpt_path, args.gpu_id)
            manifest[key]["b0"] = {**res, "beta": 0.0, "n": n_b0, "epochs": e_b0}
            if res["status"] == "success":
                success += 1
                print(f"  ✓ β=0 AUROC={res['auroc']:.4f}", flush=True)
            else:
                print(f"  ✗ β=0 failed: {res.get('status')}", flush=True)

        # Base SAE: no training needed — just record the path
        base_ckpt = f"./sae_checkpoints/llama_8b_L{layer}_LXR/sae.pt"
        manifest[key]["base"] = {
            "status": "base", "ckpt_path": base_ckpt,
            "beta": 0.0, "n": 0, "epochs": 0,
        }

    # ---- Save manifest ----
    manifest_payload = {
        "metadata": {
            "step":         2,
            "model":        "llama",
            "domain":       "toxicity",
            "completed_at": ts(),
            "layers":       args.layers,
        },
        "checkpoints": manifest,
    }
    with open(MANIFEST, "w") as f:
        json.dump(manifest_payload, f, indent=2)

    print(f"\n{'='*70}", flush=True)
    print("[STEP 2] COMPLETE", flush=True)
    print(f"Success : {success}/{total} checkpoints", flush=True)
    print(f"Manifest: {MANIFEST}", flush=True)
    print(f"Log     : {log_path}", flush=True)
    print(f"End     : {ts()}", flush=True)
    print("=" * 70, flush=True)

    tee.close()
    sys.stdout = tee._stdout


if __name__ == "__main__":
    main()
