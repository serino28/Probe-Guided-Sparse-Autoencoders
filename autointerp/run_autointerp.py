#!/usr/bin/env python3
"""
Unified autointerp runner with robust resume and test mode.

Pipeline for each (family, domain, layer, condition):
  1. extract   → {prefix}_features[_TEST].json
  2. explain   → {prefix}_explanations[_TEST].json
  3. merge     → {prefix}_features_extended[_TEST].json
  4. recall    → {prefix}_recall_scores[_TEST].json
  5. embedding → {prefix}_embedding_scores[_TEST].json

Resume logic:
  - Each step checks whether output is already complete (valid file + expected n features).
  - Explain is resumable: resumes only features without a valid explanation.
  - Recall is resumable: score_recall.py handles its own checkpoint internally.
  - A "partial" step is completed, not rewritten from scratch.

Test mode (--test):
  - 3 features, _TEST suffix, all 5 phases in sequence.
  - Does not touch real output files.

Usage:
    # Run everything (default matrix)
    python -m autointerp.run_autointerp

    # Specific subset
    python -m autointerp.run_autointerp --family llama --domain toxicity

    # End-to-end test on a single (layer, condition)
    python -m autointerp.run_autointerp \\
        --family gemma --domain toxicity --condition b0 --layers 13 --test

    # Run a single specific step
    python -m autointerp.run_autointerp --steps explain recall

    # Override Azure deployment
    python -m autointerp.run_autointerp --deployment my-deployment-name
"""

import argparse
import json
import os
import time
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

# ---------------------------------------------------------------------------
# Default run matrix
# ---------------------------------------------------------------------------

DEFAULT_RUNS = [
    # (family, domain, conditions, layers)
    # Gemma toxicity: base+ft already done (top-50), only b0 missing
    ("gemma", "toxicity",  ["b0"],               [13, 16, 24, 25]),
    ("llama", "toxicity",  ["base", "b0", "ft"], [16, 17, 18, 19]),
    ("gemma", "sentiment", ["base", "b0", "ft"], [22, 23, 24, 25]),
    ("llama", "sentiment", ["base", "b0", "ft"], [16, 17, 18, 19]),
]

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log(msg, level="INFO"):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}", flush=True)

def _fmt_duration(seconds):
    return str(timedelta(seconds=int(seconds)))


# ---------------------------------------------------------------------------
# Step status helpers
# ---------------------------------------------------------------------------

def _load_json_safe(path):
    """Load JSON; return None if missing or malformed."""
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _features_complete(path, expected_n):
    """True if features file exists, is valid, and has >= expected_n entries."""
    d = _load_json_safe(path)
    if d is None:
        return False
    return len(d.get("features", {})) >= expected_n


def _explanations_status(exp_path, feat_path):
    """
    Returns (is_complete, missing_fids) where missing_fids are feature IDs
    that still need a valid explanation (absent or [ERROR]).
    """
    feat_data = _load_json_safe(feat_path)
    if feat_data is None:
        return False, []

    all_fids = set(feat_data.get("features", {}).keys())
    exp_data = _load_json_safe(exp_path)
    existing = exp_data.get("explanations", {}) if exp_data else {}

    missing = []
    for fid in all_fids:
        entry = existing.get(fid, {})
        expl = entry.get("explanation", "")
        if not expl or expl.startswith("[ERROR"):
            missing.append(fid)

    return len(missing) == 0, missing


def _recall_complete(path, expected_n):
    """True if recall scores file exists and has >= expected_n scored features."""
    d = _load_json_safe(path)
    if d is None:
        return False
    return len(d.get("scores", {})) >= expected_n


def _embedding_complete(path, expected_n):
    """True if embedding scores file exists and has >= expected_n scored features."""
    d = _load_json_safe(path)
    if d is None:
        return False
    return len(d.get("scores", {})) >= expected_n


def _merge_complete(path):
    """True if features_extended file exists and is valid."""
    return _load_json_safe(path) is not None


# ---------------------------------------------------------------------------
# Step 1 — Extract features
# ---------------------------------------------------------------------------

def step_extract(family, domain, layer, condition, out_dir, top_k, test_mode):
    from autointerp.extract_features import extract_features
    suffix = "_TEST" if test_mode else ""
    out_path = os.path.join(out_dir, f"{family}_L{layer}_{condition}_features{suffix}.json")

    if _features_complete(out_path, top_k):
        log(f"  [SKIP] features already complete ({out_path})")
        return out_path

    log(f"  [RUN] extract_features")
    result = extract_features(
        family=family,
        domain=domain,
        layer=layer,
        condition=condition,
        output_dir=out_dir,
        top_k=top_k,
        test_mode=test_mode,
    )
    if result and _features_complete(result, top_k):
        log(f"  [OK] features → {result}")
        return result
    else:
        raise RuntimeError(f"extract_features failed or produced incomplete output: {out_path}")


# ---------------------------------------------------------------------------
# Step 2 — Generate explanations (resumable)
# ---------------------------------------------------------------------------

def step_explain(feat_path, out_dir, family, layer, condition, deployment, test_mode,
                 workers=10):
    from autointerp.explain import (
        make_azure_client,
        build_explain_prompt_with_fewshot,
        generate_explanation,
        EXPLANATION_PREFIX,
    )

    suffix = "_TEST" if test_mode else ""
    out_path = os.path.join(out_dir, f"{family}_L{layer}_{condition}_explanations{suffix}.json")

    is_complete, missing_fids = _explanations_status(out_path, feat_path)
    if is_complete:
        log(f"  [SKIP] explanations already complete ({out_path})")
        return out_path

    feat_data = _load_json_safe(feat_path)
    features = feat_data["features"]

    exp_data = _load_json_safe(out_path)
    explanations = exp_data.get("explanations", {}) if exp_data else {}

    to_process = {fid: features[fid] for fid in missing_fids if fid in features}
    n_already  = len(features) - len(to_process)
    log(f"  [RUN] explain — {len(to_process)} features to process, "
        f"{n_already} already done, {workers} workers")

    client, deployment = make_azure_client(deployment)
    log(f"  Deployment: {deployment}")

    save_lock   = threading.Lock()
    done_count  = [n_already]   # mutable for closure
    total_count = len(features)
    errors      = [0]
    step_start  = time.time()

    def _explain_one(fid, finfo):
        excerpts = finfo["explain_excerpts"]
        max_act  = finfo["max_activation"]
        messages = build_explain_prompt_with_fewshot(excerpts, fid, max_act)
        return fid, *generate_explanation(client, deployment, fid, messages)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_explain_one, fid, finfo): fid
                   for fid, finfo in to_process.items()}
        for future in as_completed(futures):
            fid, explanation, elapsed, error = future.result()

            with save_lock:
                done_count[0] += 1
                progress = f"{done_count[0]}/{total_count}"
                elapsed_total = time.time() - step_start

                if explanation:
                    if explanation.lower().startswith(EXPLANATION_PREFIX.lower()):
                        explanation = explanation[len(EXPLANATION_PREFIX):].strip()
                    entry = {"feature_idx": fid, "explanation": explanation}
                    log(f"  [{progress}] feat {fid} ({elapsed:.1f}s): \"{explanation}\"")
                else:
                    errors[0] += 1
                    entry = {"feature_idx": fid, "explanation": f"[ERROR: {error}]"}
                    log(f"  [{progress}] feat {fid}: ERROR — {str(error)[:120]}",
                        level="WARN")

                explanations[fid] = entry
                out_data = {
                    "family":       feat_data.get("family"),
                    "domain":       feat_data.get("domain"),
                    "layer":        feat_data.get("layer"),
                    "sae_type":     feat_data.get("sae_type") or feat_data.get("condition"),
                    "deployment":   deployment,
                    "test_mode":    test_mode,
                    "explanations": explanations,
                }
                with open(out_path, "w") as f:
                    json.dump(out_data, f, indent=2)

    n_valid = sum(1 for v in explanations.values()
                  if v.get("explanation") and not v["explanation"].startswith("[ERROR"))
    duration = time.time() - step_start
    log(f"  [OK] {n_valid}/{len(features)} valid  |  {errors[0]} errors  |  "
        f"elapsed {_fmt_duration(duration)}  →  {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Step 3 — Merge features + explanations → features_extended
# ---------------------------------------------------------------------------

def step_merge(feat_path, exp_path, out_dir, family, layer, condition, test_mode):
    suffix = "_TEST" if test_mode else ""
    out_path = os.path.join(out_dir, f"{family}_L{layer}_{condition}_features_extended{suffix}.json")

    if _merge_complete(out_path):
        log(f"  [SKIP] features_extended already exists ({out_path})")
        return out_path

    feat_data = _load_json_safe(feat_path)
    exp_data  = _load_json_safe(exp_path)
    if feat_data is None:
        raise RuntimeError(f"features file missing: {feat_path}")
    if exp_data is None:
        raise RuntimeError(f"explanations file missing: {exp_path}")

    features     = feat_data["features"]
    explanations = exp_data.get("explanations", {})

    merged = {}
    for fid, finfo in features.items():
        entry = explanations.get(fid, {})
        expl  = entry.get("explanation", "")
        if expl.startswith("[ERROR"):
            expl = ""
        merged[fid] = {
            "feature_idx": finfo["feature_idx"],
            "explanation": expl,
            "per_dataset": finfo.get("per_dataset", {}),
        }

    n_with = sum(1 for v in merged.values() if v["explanation"])
    out_data = {
        "family":   feat_data.get("family"),
        "domain":   feat_data.get("domain"),
        "layer":    feat_data.get("layer"),
        "sae_type": feat_data.get("sae_type") or feat_data.get("condition"),
        "features": merged,
    }
    with open(out_path, "w") as f:
        json.dump(out_data, f, indent=2)

    log(f"  [OK] merged {len(merged)} features ({n_with} with explanation) → {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Step 4 — Recall scoring (score_recall.py handles its own checkpoint)
# ---------------------------------------------------------------------------

def step_recall(family, domain, layer, condition, out_dir, deployment, test_mode, expected_n,
                workers=10):
    from autointerp.score_recall import score_recall

    suffix = "_TEST" if test_mode else ""
    out_path = os.path.join(out_dir, f"{family}_L{layer}_{condition}_recall_scores{suffix}.json")

    if _recall_complete(out_path, expected_n):
        log(f"  [SKIP] recall scores already complete ({out_path})")
        return out_path

    n_existing = len((_load_json_safe(out_path) or {}).get("scores", {}))
    if n_existing > 0:
        log(f"  [RESUME] recall — {n_existing}/{expected_n} features already scored")
    else:
        log(f"  [RUN] recall scoring ({workers} workers)")

    result = score_recall(
        family=family,
        domain=domain,
        layer=layer,
        sae_type=condition,
        input_dir=out_dir,
        output_dir=out_dir,
        deployment=deployment,
        test_mode=test_mode,
        workers=workers,
    )
    log(f"  [OK] recall → {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Step 5 — Embedding scoring
# ---------------------------------------------------------------------------

def step_embedding(family, domain, layer, condition, out_dir, test_mode, expected_n):
    from autointerp.score_embedding import score_embedding

    suffix = "_TEST" if test_mode else ""
    out_path = os.path.join(out_dir, f"{family}_L{layer}_{condition}_embedding_scores{suffix}.json")

    if _embedding_complete(out_path, expected_n):
        log(f"  [SKIP] embedding scores already complete ({out_path})")
        return out_path

    log(f"  [RUN] embedding scoring")
    result = score_embedding(
        family=family,
        domain=domain,
        layer=layer,
        sae_type=condition,
        input_dir=out_dir,
        output_dir=out_dir,
        test_mode=test_mode,
    )
    log(f"  [OK] embedding → {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Orchestrator for one (family, domain, layer, condition)
# ---------------------------------------------------------------------------

def run_one(
    family, domain, layer, condition,
    out_dir, deployment, top_k, test_mode, steps, workers=10,
    sae_index=None, sae_total=None,
):
    suffix = "_TEST" if test_mode else ""
    prefix = f"{family}_L{layer}_{condition}"
    progress_tag = f"[{sae_index}/{sae_total}]" if sae_index else ""

    paths = {
        "features":          os.path.join(out_dir, f"{prefix}_features{suffix}.json"),
        "explanations":      os.path.join(out_dir, f"{prefix}_explanations{suffix}.json"),
        "features_extended": os.path.join(out_dir, f"{prefix}_features_extended{suffix}.json"),
        "recall":            os.path.join(out_dir, f"{prefix}_recall_scores{suffix}.json"),
        "embedding":         os.path.join(out_dir, f"{prefix}_embedding_scores{suffix}.json"),
    }

    sep = "=" * 64
    log(f"\n{sep}")
    log(f"  {progress_tag} {family.upper()} {domain} L{layer} [{condition}]  "
        f"test={test_mode}  top_k={top_k}")
    log(f"  Output dir : {out_dir}")
    log(sep)

    sae_start = time.time()
    step_times = {}

    def _run_step(name, fn, *args, **kwargs):
        t0 = time.time()
        log(f"\n── {name} ──")
        result = fn(*args, **kwargs)
        dt = time.time() - t0
        step_times[name] = dt
        log(f"── {name} done in {_fmt_duration(dt)} ──")
        return result

    try:
        if "extract" in steps:
            _run_step("[1/5] Extract features", step_extract,
                      family, domain, layer, condition, out_dir, top_k, test_mode)

        if "explain" in steps:
            _run_step("[2/5] Generate explanations", step_explain,
                      paths["features"], out_dir, family, layer, condition,
                      deployment, test_mode, workers=workers)

        if "merge" in steps:
            _run_step("[3/5] Merge", step_merge,
                      paths["features"], paths["explanations"],
                      out_dir, family, layer, condition, test_mode)

        if "recall" in steps:
            _run_step("[4/5] Recall scoring", step_recall,
                      family, domain, layer, condition, out_dir,
                      deployment, test_mode, expected_n=top_k, workers=workers)

        if "embedding" in steps:
            _run_step("[5/5] Embedding scoring", step_embedding,
                      family, domain, layer, condition, out_dir,
                      test_mode, expected_n=top_k)

        total_time = time.time() - sae_start
        log(f"\n{sep}")
        log(f"  COMPLETE {progress_tag} {family} {domain} L{layer} [{condition}]  "
            f"total={_fmt_duration(total_time)}")
        for step_name, dt in step_times.items():
            log(f"    {step_name:<30s} {_fmt_duration(dt)}")
        log(sep)
        return True

    except Exception as e:
        log(f"\n  FAILED {progress_tag} {family} {domain} L{layer} [{condition}]: {e}",
            level="ERROR")
        log(traceback.format_exc(), level="ERROR")
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Unified autointerp runner")
    parser.add_argument("--family",    choices=["gemma", "llama"],                  default=None)
    parser.add_argument("--domain",    choices=["toxicity", "sentiment"],           default=None)
    parser.add_argument("--condition", choices=["base", "b0", "ft", "gsae"],        default=None)
    parser.add_argument("--layers",    nargs="+", type=int,                         default=None)
    parser.add_argument("--deployment", default=None,
                        help="Azure deployment name (default: AZURE_OPENAI_DEPLOYMENT env var)")
    parser.add_argument("--top_k",     type=int, default=50)
    parser.add_argument("--workers",   type=int, default=10,
                        help="Parallel workers for explain and recall steps (default: 10)")
    parser.add_argument("--steps",     nargs="+",
                        choices=["extract", "explain", "merge", "recall", "embedding"],
                        default=["extract", "explain", "merge", "recall", "embedding"])
    parser.add_argument("--test",      action="store_true",
                        help="Test mode: 3 features, _TEST suffix, end-to-end verification")
    args = parser.parse_args()

    top_k = 3 if args.test else args.top_k

    # Build run list from DEFAULT_RUNS filtered by CLI args
    runs = list(DEFAULT_RUNS)
    if args.family:
        runs = [(f, d, c, l) for f, d, c, l in runs if f == args.family]
    if args.domain:
        runs = [(f, d, c, l) for f, d, c, l in runs if d == args.domain]
    if args.condition:
        runs = [(f, d, [args.condition], l) for f, d, c, l in runs]
    if args.layers:
        runs = [(f, d, c, [la for la in l if la in args.layers]) for f, d, c, l in runs]
        runs = [(f, d, c, l) for f, d, c, l in runs if l]

    # Flatten run list for progress tracking
    flat_runs = []
    for (family, domain, conditions, layers) in runs:
        for layer in layers:
            for condition in conditions:
                flat_runs.append((family, domain, layer, condition))

    total = len(flat_runs)
    deployment = args.deployment or os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-oss-120b")

    sep = "=" * 64
    log(sep)
    log(f"  AUTOINTERP RUNNER")
    log(f"  SAEs to process : {total}")
    log(f"  test mode       : {args.test}")
    log(f"  top_k           : {top_k}")
    log(f"  workers         : {args.workers}")
    log(f"  deployment      : {deployment}")
    log(f"  steps           : {args.steps}")
    log(f"  vLLM URL        : {os.environ.get('VLLM_API_URL', '<not set, using Azure>')}")
    log(sep)
    log("  SAEs queued:")
    for i, (fam, dom, lay, cond) in enumerate(flat_runs, 1):
        log(f"    {i:3d}. {fam} {dom} L{lay} [{cond}]")
    log(sep)

    global_start = time.time()
    n_ok, n_fail = 0, 0
    for i, (family, domain, layer, condition) in enumerate(flat_runs, 1):
        out_dir = f"./results/{domain}/{family}_autointerp"
        os.makedirs(out_dir, exist_ok=True)
        ok = run_one(
            family, domain, layer, condition,
            out_dir, deployment,
            top_k, args.test, args.steps,
            workers=args.workers,
            sae_index=i, sae_total=total,
        )
        if ok:
            n_ok += 1
        else:
            n_fail += 1
        elapsed = time.time() - global_start
        avg = elapsed / i
        remaining = avg * (total - i)
        log(f"\n  Progress: {i}/{total} done  |  "
            f"elapsed {_fmt_duration(elapsed)}  |  "
            f"~{_fmt_duration(remaining)} remaining\n")

    log(f"\n{sep}")
    log(f"  DONE — {n_ok}/{total} OK  |  {n_fail} FAILED  |  "
        f"total {_fmt_duration(time.time() - global_start)}")
    log(sep)


if __name__ == "__main__":
    main()
