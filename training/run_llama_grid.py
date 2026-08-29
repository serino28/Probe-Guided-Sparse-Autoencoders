"""
LLaMA Toxicity Grid Search Runner — STEP 1.

Runs all 192 configurations (4 layers × 6 β × 4 N × 2 epochs) sequentially
on a single GPU, accumulates results into a single JSON file, and selects
the optimal config per layer.

Outputs:
    results/toxicity/grid_llama_topk.json        — full granular results
    results/toxicity/selected_configs_llama.json  — best config per layer
    logs/step1/STEP1_llama_toxicity_grid_<ts>.log — full run log

Usage:
    python -m training.run_llama_grid [--gpu_id 1] [--resume]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

BETA_CLASS    = [1.0, 5.0, 10.0, 15.0, 20.0, 50.0]
TRAIN_SAMPLES = [40000, 60000, 80000, 100000]
EPOCHS        = [3, 5]
LAYERS        = [16, 17, 18, 19]

RESULTS_DIR   = "./results/toxicity"
OUTPUT_PATH   = os.path.join(RESULTS_DIR, "grid_llama_topk.json")
SELECTED_PATH = os.path.join(RESULTS_DIR, "selected_configs_llama.json")
BASE_METRICS  = os.path.join(RESULTS_DIR, "base_metrics_llama.json")
LOG_DIR       = "./logs/step1"


class Tee:
    """Write every print() call to both stdout and a log file."""

    def __init__(self, log_path: str):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self._file = open(log_path, "w", buffering=1)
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


def run_job(layer: int, beta_class: float, train_samples: int, epochs: int,
            gpu_id: int) -> dict:
    """Spawn a single training job and return its metrics dict."""
    cmd = [
        sys.executable, "-m", "training.train_llama_topk",
        "--layer",         str(layer),
        "--beta_class",    str(beta_class),
        "--train_samples", str(train_samples),
        "--epochs",        str(epochs),
        "--gpu_id",        str(gpu_id),
        "--base_metrics_path", BASE_METRICS,
    ]

    env = os.environ.copy()
    # Do NOT restrict CUDA_VISIBLE_DEVICES — let the subprocess use gpu_id directly.
    # Setting CUDA_VISIBLE_DEVICES=N remaps the selected GPU to cuda:0, conflicting
    # with --gpu_id N which requests cuda:N from the full device list.

    t0 = time.time()
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=10800, env=env
        )
        elapsed = time.time() - t0

        if result.returncode == 0:
            for line in reversed(result.stdout.strip().split("\n")):
                try:
                    m = json.loads(line)
                    if "auroc" in m:
                        return {"status": "success", "train_time_sec": elapsed, **m}
                except json.JSONDecodeError:
                    continue
            return {
                "layer": layer, "beta_class": beta_class,
                "train_samples": train_samples, "epochs": epochs,
                "status": "no_metrics", "train_time_sec": elapsed,
                "stdout_tail": result.stdout[-1000:],
                "error": "no JSON metrics in stdout",
            }
        else:
            return {
                "layer": layer, "beta_class": beta_class,
                "train_samples": train_samples, "epochs": epochs,
                "status": "failed", "train_time_sec": elapsed,
                "stdout_tail": result.stdout[-500:],
                "error": result.stderr,         # full stderr, not truncated
            }

    except subprocess.TimeoutExpired:
        return {
            "layer": layer, "beta_class": beta_class,
            "train_samples": train_samples, "epochs": epochs,
            "status": "timeout", "train_time_sec": 10800,
            "error": "exceeded 3h timeout",
        }
    except Exception as exc:
        return {
            "layer": layer, "beta_class": beta_class,
            "train_samples": train_samples, "epochs": epochs,
            "status": "error", "train_time_sec": time.time() - t0,
            "error": str(exc),
        }


def build_job_key(layer, beta_class, train_samples, epochs) -> tuple:
    return (layer, float(beta_class), int(train_samples), int(epochs))


def select_configs(runs: list) -> dict:
    """Per layer, pick the run with highest AUROC among successful runs."""
    best = {}
    for r in runs:
        if r.get("status") != "success":
            continue
        layer = r["layer"]
        if layer not in best or r["auroc"] > best[layer]["auroc"]:
            best[layer] = r
    return {
        str(layer): {
            "beta_class":    b["beta_class"],
            "train_samples": b["train_samples"],
            "epochs":        b["epochs"],
            "auroc":         b["auroc"],
            "r2":            b.get("r2"),
            "mse":           b.get("mse"),
            "l0":            b.get("l0"),
        }
        for layer, b in best.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", type=int, default=1)
    parser.add_argument("--resume", action="store_true",
                        help="Skip jobs already recorded as successful in the output JSON")
    args = parser.parse_args()

    # ---- Set up logging (tee: stdout + named log file) ----
    log_filename = f"STEP1_llama_toxicity_grid_{ts_file()}.log"
    log_path = os.path.join(LOG_DIR, log_filename)
    tee = Tee(log_path)
    sys.stdout = tee

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ---- Resume: load existing successful runs ----
    existing_runs = []
    completed_keys = set()
    if args.resume and os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH) as f:
            data = json.load(f)
        # Keep only successful runs — failed ones are discarded so they get
        # retried cleanly without creating duplicate entries in the JSON.
        existing_runs = [r for r in data.get("runs", []) if r.get("status") == "success"]
        for r in existing_runs:
            completed_keys.add(
                build_job_key(r["layer"], r["beta_class"],
                              r["train_samples"], r["epochs"])
            )
        n_failed = len(data.get("runs", [])) - len(existing_runs)
        print(
            f"Resume: {len(completed_keys)} successful, {n_failed} failed (will retry).",
            flush=True,
        )

    # ---- Build pending job list ----
    all_jobs = [
        (layer, bc, ns, ep)
        for layer in LAYERS
        for bc    in BETA_CLASS
        for ns    in TRAIN_SAMPLES
        for ep    in EPOCHS
    ]
    pending = [j for j in all_jobs if build_job_key(*j) not in completed_keys]

    total       = len(all_jobs)
    done_so_far = len(completed_keys)

    print("=" * 70, flush=True)
    print(f"[STEP 1] LLaMA Toxicity Grid Search", flush=True)
    print(f"Log   : {log_path}", flush=True)
    print(f"Total : {total} jobs  |  Pending: {len(pending)}  |  GPU: {args.gpu_id}", flush=True)
    print(f"Grid  : β={BETA_CLASS}", flush=True)
    print(f"        N={TRAIN_SAMPLES}", flush=True)
    print(f"        E={EPOCHS}", flush=True)
    print(f"Start : {ts()}", flush=True)
    print("=" * 70, flush=True)

    runs    = list(existing_runs)
    success = sum(1 for r in runs if r.get("status") == "success")

    for i, (layer, bc, ns, ep) in enumerate(pending, start=1):
        print(
            f"\n[{done_so_far + i}/{total}] L{layer} β={bc} N={ns} E={ep} ...",
            flush=True,
        )
        result = run_job(layer, bc, ns, ep, args.gpu_id)
        runs.append(result)

        if result["status"] == "success":
            success += 1
            print(
                f"  ✓  AUROC={result['auroc']:.4f}  R²={result.get('r2',0):.4f}"
                f"  L0={result.get('l0',0):.1f}  MSE={result.get('mse',0):.6f}"
                f"  ({result['train_time_sec']:.0f}s)",
                flush=True,
            )
        else:
            # Print full error to log for easy debugging
            print(
                f"  ✗  {result['status']}: {result.get('error','')[:300]}",
                flush=True,
            )

        # Incremental JSON save after every job
        payload = {
            "metadata": {
                "model":        "llama",
                "domain":       "toxicity",
                "step":         1,
                "log":          log_path,
                "grid": {
                    "beta_class":    BETA_CLASS,
                    "train_samples": TRAIN_SAMPLES,
                    "epochs":        EPOCHS,
                    "layers":        LAYERS,
                },
                "started_at":   ts(),
                "jobs_total":   total,
                "jobs_success": success,
            },
            "runs": runs,
        }
        with open(OUTPUT_PATH, "w") as f:
            json.dump(payload, f, indent=2)

    # Final save
    payload["metadata"]["completed_at"] = ts()
    payload["metadata"]["jobs_success"]  = success
    with open(OUTPUT_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    # Select optimal config per layer
    selected = select_configs(runs)
    with open(SELECTED_PATH, "w") as f:
        json.dump(selected, f, indent=2)

    print("\n" + "=" * 70, flush=True)
    print("[STEP 1] COMPLETE", flush=True)
    print(f"Success : {success}/{total}", flush=True)
    print(f"Results : {OUTPUT_PATH}", flush=True)
    print(f"Selected: {SELECTED_PATH}", flush=True)
    print(f"Log     : {log_path}", flush=True)
    print(f"End     : {ts()}", flush=True)
    print("=" * 70, flush=True)

    if selected:
        print("\nOptimal configs per layer:", flush=True)
        for layer_key, cfg in sorted(selected.items()):
            print(
                f"  L{layer_key}: β={cfg['beta_class']} N={cfg['train_samples']}"
                f" E={cfg['epochs']} → AUROC={cfg['auroc']:.4f}",
                flush=True,
            )

    tee.close()
    sys.stdout = tee._stdout


if __name__ == "__main__":
    main()
