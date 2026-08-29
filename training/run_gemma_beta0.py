"""
Gemma Toxicity β=0 Training Runner — STEP 4.

Orchestrates the full pipeline for GPU 0 (parallel to LLaMA grid on GPU 1):
  1. Download missing GemmaScope SAE checkpoints (L16/L24/L25)
  2. Extract missing Gemma activations (L16/L24/L25)
  3. Train β=0 (MSE only) for L13, L16, L24, L25
  4. Save checkpoints + per-layer JSON metrics

Outputs:
    models/toxicity/gemma/gemma_L{layer}_B0.0_N100000_E5.pt  (x4)
    results/toxicity/gemma_beta0_training.json
    logs/step4/STEP4_gemma_toxicity_beta0_<ts>.log

Usage:
    python -m training.run_gemma_beta0 [--gpu_id 0] [--skip_download] [--skip_extract]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

LAYERS        = [13, 16, 24, 25]
TRAIN_SAMPLES = 100000
EPOCHS        = 5

RESULTS_DIR   = "./results/toxicity"
OUTPUT_PATH   = os.path.join(RESULTS_DIR, "gemma_beta0_training.json")
LOG_DIR       = "./logs/step4"


class Tee:
    """Duplicate every print() to stdout and a log file."""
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


def run_step(cmd: list, desc: str, timeout: int = 7200) -> bool:
    """Run a subprocess, streaming its output to stdout. Returns True on success."""
    print(f"\n>>> {desc}", flush=True)
    print(f"    cmd: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1
        )
        for line in proc.stdout:
            print("  " + line, end="", flush=True)
        proc.wait(timeout=timeout)
        elapsed = time.time() - t0
        if proc.returncode == 0:
            print(f"    ✓ done ({elapsed:.0f}s)", flush=True)
            return True
        else:
            print(f"    ✗ failed (rc={proc.returncode}, {elapsed:.0f}s)", flush=True)
            return False
    except subprocess.TimeoutExpired:
        proc.kill()
        print(f"    ✗ TIMEOUT after {timeout}s", flush=True)
        return False
    except Exception as exc:
        print(f"    ✗ ERROR: {exc}", flush=True)
        return False


def train_layer(layer: int, gpu_id: int) -> dict:
    """Train β=0 for a single layer. Returns metrics dict."""
    cmd = [
        sys.executable, "-m", "training.train_gemma_beta0",
        "--layer",         str(layer),
        "--train_samples", str(TRAIN_SAMPLES),
        "--epochs",        str(EPOCHS),
        "--gpu_id",        str(gpu_id),
    ]
    t0 = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=14400)
        elapsed = time.time() - t0

        # Stream captured output to our tee'd stdout
        for line in result.stdout.split("\n"):
            if line.strip():
                print("  " + line, flush=True)

        if result.returncode == 0:
            for line in reversed(result.stdout.strip().split("\n")):
                try:
                    m = json.loads(line)
                    if "auroc" in m:
                        return {"status": "success", "train_time_sec": elapsed, **m}
                except json.JSONDecodeError:
                    continue
            return {"layer": layer, "status": "no_metrics",
                    "train_time_sec": elapsed,
                    "error": "no JSON metrics in stdout"}
        else:
            print("  STDERR:", result.stderr[-600:], flush=True)
            return {"layer": layer, "status": "failed",
                    "train_time_sec": elapsed, "error": result.stderr}

    except subprocess.TimeoutExpired:
        return {"layer": layer, "status": "timeout",
                "train_time_sec": 14400, "error": "exceeded 4h timeout"}
    except Exception as exc:
        return {"layer": layer, "status": "error",
                "train_time_sec": time.time() - t0, "error": str(exc)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id",       type=int, default=0)
    parser.add_argument("--skip_download", action="store_true",
                        help="Skip SAE checkpoint download")
    parser.add_argument("--skip_extract", action="store_true",
                        help="Skip activation extraction")
    parser.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    args = parser.parse_args()

    # ---- Logging ----
    log_path = os.path.join(LOG_DIR, f"STEP4_gemma_toxicity_beta0_{ts_file()}.log")
    tee = Tee(log_path)
    sys.stdout = tee

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 70, flush=True)
    print("[STEP 4] Gemma Toxicity β=0 Training", flush=True)
    print(f"Log     : {log_path}", flush=True)
    print(f"Layers  : {args.layers}", flush=True)
    print(f"Config  : N={TRAIN_SAMPLES}  E={EPOCHS}  β=0.0  GPU={args.gpu_id}", flush=True)
    print(f"Start   : {ts()}", flush=True)
    print("=" * 70, flush=True)

    # ---- Step 4a: Download missing SAE checkpoints ----
    if not args.skip_download:
        missing_saes = [
            l for l in args.layers
            if not os.path.exists(f"./sae_checkpoints/gemma_2b_L{l}/sae.pt")
        ]
        if missing_saes:
            ok = run_step(
                [sys.executable, "-m", "data.download_gemma_saes",
                 "--layers"] + [str(l) for l in missing_saes],
                desc=f"Download SAEs for L{missing_saes}",
                timeout=1800,
            )
            if not ok:
                print("ERROR: SAE download failed. Aborting.", flush=True)
                tee.close()
                sys.exit(1)
        else:
            print("\n>>> SAE checkpoints: all present — skip download", flush=True)

    # ---- Step 4b: Extract missing activations ----
    if not args.skip_extract:
        missing_data = [
            l for l in args.layers
            if any(
                not os.path.exists(f"./data_raw/gemma/gemma_{s}_L{l}.pt")
                for s in ["probe_8k", "tuning_100k", "test_rest"]
            )
        ]
        if missing_data:
            ok = run_step(
                [sys.executable, "-m", "data.extract_gemma_activations",
                 "--layers"] + [str(l) for l in missing_data]
                + ["--gpu_id", str(args.gpu_id)],
                desc=f"Extract activations for L{missing_data}",
                timeout=10800,   # up to 3h
            )
            if not ok:
                print("ERROR: Activation extraction failed. Aborting.", flush=True)
                tee.close()
                sys.exit(1)
        else:
            print("\n>>> Activation files: all present — skip extraction", flush=True)

    # ---- Step 4c: Train β=0 for each layer ----
    print(f"\n{'='*70}", flush=True)
    print(f"Training β=0 for {len(args.layers)} layers...", flush=True)
    print(f"{'='*70}", flush=True)

    results = []
    success = 0
    for layer in args.layers:
        print(f"\n[Layer {layer}] Training β=0 ...", flush=True)
        res = train_layer(layer, args.gpu_id)
        results.append(res)

        if res["status"] == "success":
            success += 1
            print(
                f"  ✓  L{layer}: AUROC={res['auroc']:.4f}  R²={res.get('r2',0):.4f}"
                f"  L0={res.get('l0',0):.1f}  MSE={res.get('mse',0):.6f}"
                f"  ({res['train_time_sec']:.0f}s)",
                flush=True,
            )
        else:
            print(
                f"  ✗  L{layer}: {res['status']}: {str(res.get('error',''))[:200]}",
                flush=True,
            )

    # ---- Save results ----
    payload = {
        "metadata": {
            "model":         "gemma",
            "domain":        "toxicity",
            "step":          4,
            "condition":     "beta0",
            "train_samples": TRAIN_SAMPLES,
            "epochs":        EPOCHS,
            "beta_class":    0.0,
            "log":           log_path,
            "completed_at":  ts(),
            "layers_success": success,
            "layers_total":   len(args.layers),
        },
        "results": results,
    }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n{'='*70}", flush=True)
    print("[STEP 4] COMPLETE", flush=True)
    print(f"Success : {success}/{len(args.layers)} layers", flush=True)
    print(f"Results : {OUTPUT_PATH}", flush=True)
    print(f"Log     : {log_path}", flush=True)
    print(f"End     : {ts()}", flush=True)
    print("=" * 70, flush=True)

    tee.close()
    sys.stdout = tee._stdout


if __name__ == "__main__":
    main()
