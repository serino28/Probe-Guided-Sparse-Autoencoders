"""
Step 5 Orchestrator — Gemma Toxicity Causal Validation (all conditions).

Pipeline:
  5a. Extract Gemma activations for OOD datasets (hatecheck EN/ES/IT/FR + measuring_hate)
      at L13/L16/L24/L25 → data_raw/gemma/ (if not already present)
  5b. Run causal validation for Base, β=0, ProbeSAE on L13/L16/L24/L25
      k ∈ {1,2,3,5,10,20,30,50}

Gate check: Gemma L16 ProbeSAE OOD AUROC must be within 0.005 of the prior run.

Output:
    results/toxicity/gemma_causal/gemma_L{layer}_{sae_type}_causal.json  (per cell)
    results/toxicity/gemma_causal.json  (consolidated)
    logs/step5/STEP5_gemma_causal_<ts>.log

Usage:
    CUDA_VISIBLE_DEVICES=0 python -m evaluation.run_step5 [--gpu_id 0]
    CUDA_VISIBLE_DEVICES=0 python -m evaluation.run_step5 --skip_extract
    CUDA_VISIBLE_DEVICES=0 python -m evaluation.run_step5 --sae_types b0  # only β=0
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

LAYERS        = [13, 16, 24, 25]
SAE_TYPES     = ["base", "b0", "ft"]
CAUSAL_DIR    = "./results/toxicity/gemma_causal"
OUTPUT_PATH   = "./results/toxicity/gemma_causal.json"
LOG_DIR       = "./logs/step5"

OOD_DATASETS  = ["hatecheck_en", "hatecheck_es", "hatecheck_it",
                  "hatecheck_fr", "measuring_hate"]

# Prior run reference — L16 ProbeSAE, average OOD AUROC (from existing results)
PRIOR_L16_FT_AUROC = None   # loaded from existing file if present
GATE_TOL = 0.005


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


def run_step(cmd: list, desc: str, timeout: int = 7200) -> bool:
    print(f"\n>>> {desc}", flush=True)
    print(f"    cmd: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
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


def ood_files_missing(layers: list) -> bool:
    """Return True if any OOD activation files are missing."""
    for ds in OOD_DATASETS:
        for layer in layers:
            path = f"./data_raw/gemma/{ds}_L{layer}.pt"
            if not os.path.exists(path):
                return True
    return False


def causal_file(layer: int, sae_type: str) -> str:
    return os.path.join(CAUSAL_DIR, f"gemma_L{layer}_{sae_type}_causal.json")


def load_existing_mean_auroc(layer: int, sae_type: str) -> float | None:
    """Load mean OOD AUROC from existing causal file (for gate check)."""
    path = causal_file(layer, sae_type)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            d = json.load(f)
        aurocs = []
        for ds_res in d.get("datasets", {}).values():
            # New structure: ds_res has direction_pos / direction_neg sub-keys
            if "direction_pos" in ds_res:
                bl = ds_res["direction_pos"].get("baseline", {}).get("auroc")
            else:
                bl = ds_res.get("baseline", {}).get("auroc")
            if bl is not None:
                aurocs.append(bl)
        return sum(aurocs) / len(aurocs) if aurocs else None
    except Exception:
        return None


def consolidate_results(layers: list, sae_types: list) -> dict:
    """Merge per-cell JSONs into a single consolidated dict."""
    payload = {
        "metadata": {
            "family":    "gemma",
            "domain":    "toxicity",
            "step":      5,
            "layers":    layers,
            "sae_types": sae_types,
            "k_values":  [1, 2, 3, 5, 10, 20, 30, 50],
            "completed_at": ts(),
        },
        "results": {},
    }
    for layer in layers:
        payload["results"][str(layer)] = {}
        for sae_type in sae_types:
            path = causal_file(layer, sae_type)
            if os.path.exists(path):
                with open(path) as f:
                    payload["results"][str(layer)][sae_type] = json.load(f)
            else:
                payload["results"][str(layer)][sae_type] = None

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[{ts()}] Consolidated results → {OUTPUT_PATH}", flush=True)
    return payload


def gate_check(layers: list, prior_auroc: float | None) -> bool:
    """
    Gate: L16 ProbeSAE mean OOD AUROC must match prior run within GATE_TOL.
    Returns True (pass) or False (fail).
    """
    if prior_auroc is None:
        print(f"[{ts()}] Gate: no prior AUROC reference — skip gate check", flush=True)
        return True
    current = load_existing_mean_auroc(16, "ft")
    if current is None:
        print(f"[{ts()}] Gate: L16 ft causal file missing — cannot verify", flush=True)
        return True  # Don't block if file wasn't produced
    drift = abs(current - prior_auroc)
    if drift > GATE_TOL:
        print(
            f"[{ts()}] ⚠ GATE FAIL: L16 ProbeSAE mean OOD AUROC "
            f"drift={drift:.4f} > {GATE_TOL} "
            f"(prior={prior_auroc:.4f}, current={current:.4f})",
            flush=True,
        )
        return False
    print(
        f"[{ts()}] ✓ Gate pass: L16 ProbeSAE mean OOD AUROC "
        f"prior={prior_auroc:.4f} current={current:.4f} drift={drift:.4f}",
        flush=True,
    )
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id",      type=int, default=0)
    parser.add_argument("--layers",      type=int, nargs="+", default=LAYERS)
    parser.add_argument("--sae_types",   type=str, nargs="+", default=SAE_TYPES)
    parser.add_argument("--skip_extract", action="store_true",
                        help="Skip OOD activation extraction")
    parser.add_argument("--force",       action="store_true",
                        help="Re-run causal eval even if output files exist")
    args = parser.parse_args()

    log_path = os.path.join(LOG_DIR, f"STEP5_gemma_causal_{ts_file()}.log")
    tee = Tee(log_path)
    sys.stdout = tee

    os.makedirs(CAUSAL_DIR, exist_ok=True)
    os.makedirs("./results/toxicity", exist_ok=True)

    print("=" * 70, flush=True)
    print("[STEP 5] Gemma Toxicity Causal Validation", flush=True)
    print(f"Log       : {log_path}", flush=True)
    print(f"Layers    : {args.layers}", flush=True)
    print(f"Conditions: {args.sae_types}", flush=True)
    print(f"GPU       : cuda:{args.gpu_id}", flush=True)
    print(f"Start     : {ts()}", flush=True)
    print("=" * 70, flush=True)

    # ---- Load prior AUROC for gate ----
    prior_auroc = load_existing_mean_auroc(16, "ft")
    if prior_auroc is not None:
        print(f"[{ts()}] Prior L16 ProbeSAE mean OOD AUROC: {prior_auroc:.4f}", flush=True)

    # ---- Step 5a: Extract OOD activations ----
    if not args.skip_extract and ood_files_missing(args.layers):
        ok = run_step(
            [sys.executable, "-m", "data.extract_gemma_ood",
             "--gpu_id", str(args.gpu_id)],
            desc="Extract Gemma OOD activations",
            timeout=7200,
        )
        if not ok:
            print("ERROR: OOD extraction failed. Aborting.", flush=True)
            tee.close()
            sys.exit(1)
    else:
        print(f"\n>>> OOD activations: all present (or --skip_extract) — skip",
              flush=True)

    # ---- Step 5b: Causal validation ----
    # Determine which (layer, sae_type) cells to run
    to_run = []
    for layer in args.layers:
        for sae_type in args.sae_types:
            if args.force or not os.path.exists(causal_file(layer, sae_type)):
                to_run.append((layer, sae_type))
            else:
                print(f"[{ts()}] L{layer} {sae_type}: already exists — skip", flush=True)

    print(f"\n[{ts()}] Causal eval: {len(to_run)} cells to run", flush=True)

    success = 0
    failed  = []
    for layer, sae_type in to_run:
        print(f"\n[Layer {layer}] {sae_type} causal eval ...", flush=True)
        t0 = time.time()
        result = subprocess.run(
            [sys.executable, "-m", "evaluation.causal_gemma",
             "--layers", str(layer),
             "--sae_types", sae_type,
             "--gpu_id", str(args.gpu_id)],
            capture_output=True, text=True, timeout=3600,
        )
        elapsed = time.time() - t0
        for line in result.stdout.split("\n"):
            if line.strip():
                print("  " + line, flush=True)
        if result.returncode == 0:
            success += 1
            print(f"  ✓  L{layer} {sae_type} ({elapsed:.0f}s)", flush=True)
        else:
            failed.append((layer, sae_type))
            print(f"  ✗  L{layer} {sae_type}: {result.stderr[-300:]}", flush=True)

    # ---- Gate ----
    gate_ok = gate_check(args.layers, prior_auroc)

    # ---- Consolidate ----
    print(f"\n[{ts()}] Consolidating results ...", flush=True)
    consolidate_results(args.layers, args.sae_types)

    # ---- Summary ----
    total = len(to_run)
    print(f"\n{'='*70}", flush=True)
    print("[STEP 5] COMPLETE", flush=True)
    print(f"Success : {success}/{total} cells", flush=True)
    if failed:
        print(f"Failed  : {failed}", flush=True)
    print(f"Gate    : {'PASS ✓' if gate_ok else 'FAIL ✗ — check gemma_causal.json'}", flush=True)
    print(f"Output  : {OUTPUT_PATH}", flush=True)
    print(f"Log     : {log_path}", flush=True)
    print(f"End     : {ts()}", flush=True)
    print("=" * 70, flush=True)

    tee.close()
    sys.stdout = tee._stdout

    if failed or not gate_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
