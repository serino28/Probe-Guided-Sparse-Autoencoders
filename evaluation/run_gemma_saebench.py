"""
Gemma SAEBench — base / β=0 / ProbeSAE (ft), all 4 layers.

Evaluates CE-loss score, KL score, explained variance, L0, MSE, CosSim
on NeelNanda/pile-10k using SAEBench's official core evaluation.

Requires: sae_bench (added via .pth), transformer_lens

Checkpoint paths (current convention):
  base: sae_checkpoints/gemma_2b_L{layer}/sae.pt        (GemmaScope canonical)
  b0:   models/toxicity/gemma/gemma_L{layer}_B0.0_N100000_E5.pt
  ft:   models/toxicity/gemma/gemma_L{layer}_B1.0_N100000.pt

Output:
  results/toxicity/gemma_saebench.json
  results/toxicity/gemma_saebench_table.txt
  logs/step4_eval/gemma_saebench_<ts>.log

Usage:
  CUDA_VISIBLE_DEVICES=0 python -m evaluation.run_gemma_saebench [--fast] [--layers 13 16] [--conditions base b0 ft]
"""
import argparse
import gc
import json
import os
import sys
from copy import deepcopy
from datetime import datetime

import torch
import transformer_lens
from sae_bench.evals.core.eval_config import CoreEvalConfig
from sae_bench.evals.core.main import run_evals
from sae_lens import SAE, ActivationsStore
from sae_lens.saes.jumprelu_sae import JumpReLUSAE
from sae_lens import SAEConfig

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

LAYERS     = [13, 16, 24, 25]
CONDITIONS = ["base", "b0", "ft"]
SAE_DIR    = "./sae_checkpoints"
MODELS_DIR = "./models/toxicity/gemma"
RESULTS    = "./results/toxicity"
LOG_DIR    = "./logs/step4_eval"

SAE_IDS = {
    13: "layer_13/width_16k/canonical",
    16: "layer_16/width_16k/canonical",
    24: "layer_24/width_16k/canonical",
    25: "layer_25/width_16k/canonical",
}

B0_CKPT = {l: os.path.join(MODELS_DIR, f"gemma_L{l}_B0.0_N100000_E5.pt") for l in LAYERS}
FT_CKPT = {l: os.path.join(MODELS_DIR, f"gemma_L{l}_B1.0_N100000.pt")    for l in LAYERS}


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._f = open(path, "w", buffering=1)
        self._s = sys.stdout
        self._stdout = sys.stdout

    def write(self, d):
        self._s.write(d); self._f.write(d)

    def flush(self):
        self._s.flush(); self._f.flush()

    def close(self):
        self._f.close()


def ts():      return datetime.now().strftime("%H:%M:%S")
def ts_long(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def ts_file(): return datetime.now().strftime("%Y%m%d_%H%M%S")
def log(msg):  print(f"[{ts()}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# SAE Loading
# ---------------------------------------------------------------------------

def _patch_cfg_for_saebench(sae):
    """
    SAEBench accesses sae.cfg.hook_name, .hook_layer, etc.
    sae_lens ≥6.x stores some of these under cfg.metadata — copy them up.
    """
    cfg  = sae.cfg
    meta = getattr(cfg, "metadata", None)

    def _get(obj, key, default=None):
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    fields = {
        "hook_name":       _get(meta, "hook_name"),
        "hook_head_index": _get(meta, "hook_head_index"),
        "model_name":      _get(meta, "model_name"),
        "context_size":    _get(meta, "context_size", 128),
        "dataset_path":    _get(meta, "dataset_path", "NeelNanda/pile-10k"),
        "prepend_bos":     _get(meta, "prepend_bos", True),
        "model_from_pretrained_kwargs": {},
        "training_tokens":  int(1e9),
        "finetuning_scaling_factor": False,
    }

    # Derive hook_layer from hook_name  →  "blocks.13.hook_resid_post" → 13
    hook_name = fields.get("hook_name") or ""
    if "blocks." in hook_name:
        try:
            fields["hook_layer"] = int(hook_name.split(".")[1])
        except (IndexError, ValueError):
            pass

    for k, v in fields.items():
        if not hasattr(cfg, k):
            setattr(cfg, k, v)

    # Patch to_dict so SAEBench can serialise cfg
    orig = getattr(cfg, "to_dict", None)
    if orig:
        def patched():
            d = orig()
            for k, v in fields.items():
                if k not in d:
                    d[k] = v
            return d
        cfg.to_dict = patched


def load_base_sae(layer: int) -> SAE:
    """Load GemmaScope canonical SAE via sae_lens.from_pretrained."""
    log(f"  [base L{layer}] loading via sae_lens.from_pretrained ...")
    sae = SAE.from_pretrained(
        release="gemma-scope-2b-pt-res-canonical",
        sae_id=SAE_IDS[layer],
        device="cpu",
    )
    _patch_cfg_for_saebench(sae)
    sae.to(dtype=torch.float32)
    return sae


def _load_finetuned_sae(ckpt_path: str, base_sae: SAE, label: str) -> SAE:
    """
    Load a fine-tuned JumpReLU SAE (β=0 or ft) by:
      1. Extracting sae.* keys from model_state
      2. Building a fresh JumpReLUSAE from sae_cfg in the checkpoint
      3. Copying cfg metadata from base_sae for SAEBench compatibility
    """
    if not os.path.exists(ckpt_path):
        log(f"  ⚠ checkpoint not found: {ckpt_path}")
        return None

    log(f"  [{label}] loading from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    sae_cfg_dict = {**ckpt["sae_cfg"], "architecture": "jumprelu"}
    sae_state = {
        k.replace("sae.", ""): v
        for k, v in ckpt["model_state"].items()
        if k.startswith("sae.")
    }

    new_sae = JumpReLUSAE(SAEConfig.from_dict(sae_cfg_dict))
    new_sae.load_state_dict(sae_state, strict=False)
    new_sae.to(dtype=torch.float32)

    # Copy cfg from base so SAEBench can find hook_name, model_name etc.
    new_sae.cfg = deepcopy(base_sae.cfg)
    new_sae.eval()
    return new_sae


# ---------------------------------------------------------------------------
# Eval helpers
# ---------------------------------------------------------------------------

def make_eval_config(fast: bool = False) -> CoreEvalConfig:
    n_recon    = 20 if not fast else 4
    n_sparsity = 10 if not fast else 2
    return CoreEvalConfig(
        n_eval_reconstruction_batches=n_recon,
        n_eval_sparsity_variance_batches=n_sparsity,
        batch_size_prompts=4,
        context_size=128,
        dataset="NeelNanda/pile-10k",
        compute_ce_loss=True,
        compute_kl=True,
        compute_l2_norms=True,
        compute_sparsity_metrics=True,
        compute_variance_metrics=True,
        compute_featurewise_density_statistics=False,
        compute_featurewise_weight_based_metrics=False,
    )


def _flatten_result(raw) -> dict:
    """Flatten nested SAEBench result dict → single-level float dict."""
    if isinstance(raw, tuple):
        raw = raw[0]
    flat = {}
    if not isinstance(raw, dict):
        return flat
    for group_val in raw.values():
        if isinstance(group_val, dict):
            for metric_name, metric_val in group_val.items():
                if hasattr(metric_val, "item"):
                    metric_val = metric_val.item()
                try:
                    flat[metric_name] = round(float(metric_val), 6)
                except (TypeError, ValueError):
                    flat[metric_name] = metric_val
    return flat


def eval_sae(tag: str, sae, act_store, model, eval_cfg) -> dict:
    log(f"  → evaluating {tag}")
    raw    = run_evals(sae=sae, activation_store=act_store,
                       model=model, eval_config=eval_cfg, verbose=False)
    result = _flatten_result(raw)
    l0  = result.get("l0",                       float("nan"))
    ce  = result.get("ce_loss_score",             float("nan"))
    kl  = result.get("kl_div_score",              float("nan"))
    ev  = result.get("explained_variance_legacy", float("nan"))
    mse = result.get("mse",                       float("nan"))
    cos = result.get("cossim",                    float("nan"))
    log(f"    L0={l0:.1f}  CE={ce:.4f}  KL={kl:.4f}  "
        f"ExplVar={ev:.4f}  MSE={mse:.4f}  CosSim={cos:.4f}")
    return result


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_gemma_saebench(layers: list, conditions: list,
                       fast: bool, device: str) -> dict:
    log(f"\nLoading Gemma-2-2B (bfloat16) ...")
    model = transformer_lens.HookedTransformer.from_pretrained(
        "gemma-2-2b", device=device, dtype=torch.bfloat16
    )
    model.eval()
    log("✓ Model loaded")

    eval_cfg = make_eval_config(fast=fast)
    results  = {}

    for layer in layers:
        log(f"\n{'─'*50}")
        log(f"Layer {layer}")

        # Always load base first (needed as template for b0/ft cfg)
        base_sae = load_base_sae(layer)
        act_store = ActivationsStore.from_sae(
            model=model, sae=base_sae,
            dataset="NeelNanda/pile-10k",
            streaming=True,
            store_batch_size_prompts=8,
            n_batches_in_buffer=8,
            device=device,
        )

        layer_res = {}

        if "base" in conditions:
            base_sae.to(device)
            layer_res["base"] = eval_sae(f"L{layer}_base", base_sae,
                                         act_store, model, eval_cfg)
            base_sae.cpu()

        if "b0" in conditions:
            b0_sae = _load_finetuned_sae(B0_CKPT[layer], base_sae, f"b0 L{layer}")
            if b0_sae is not None:
                b0_sae.to(device)
                layer_res["b0"] = eval_sae(f"L{layer}_b0", b0_sae,
                                           act_store, model, eval_cfg)
                b0_sae.cpu()
                del b0_sae

        if "ft" in conditions:
            ft_sae = _load_finetuned_sae(FT_CKPT[layer], base_sae, f"ft L{layer}")
            if ft_sae is not None:
                ft_sae.to(device)
                layer_res["ft"] = eval_sae(f"L{layer}_ft", ft_sae,
                                           act_store, model, eval_cfg)
                ft_sae.cpu()
                del ft_sae

        results[str(layer)] = layer_res

        del act_store, base_sae
        torch.cuda.empty_cache()
        gc.collect()

    del model
    torch.cuda.empty_cache()
    gc.collect()
    return results


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

METRICS_DISPLAY = [
    ("l0",                        "L0",        "{:.1f}"),
    ("ce_loss_score",             "CE Score",  "{:.4f}"),
    ("kl_div_score",              "KL Score",  "{:.4f}"),
    ("explained_variance_legacy", "ExplVar",   "{:.4f}"),
    ("mse",                       "MSE",       "{:.4f}"),
    ("cossim",                    "CosSim",    "{:.4f}"),
    ("l2_ratio",                  "L2 Ratio",  "{:.4f}"),
]


def print_table(results: dict, conditions: list) -> str:
    col_w = 10
    cond_labels = conditions
    header = f"{'Layer':>7}"
    for cond in cond_labels:
        for _, label, _ in METRICS_DISPLAY:
            header += f"  {label+'/'+cond:>{col_w}}"

    sep = "=" * len(header)
    lines = [sep, "Gemma SAEBench — base / β=0 / ft", sep, header, "-" * len(header)]

    for layer_key in sorted(results, key=int):
        row = f"L{layer_key:>5}"
        conds = results[layer_key]
        for cond in cond_labels:
            d = conds.get(cond) or {}
            for mkey, _, fmt in METRICS_DISPLAY:
                val = d.get(mkey)
                if val is None or (isinstance(val, float) and val != val):
                    row += f"  {'N/A':>{col_w}}"
                else:
                    row += f"  {fmt.format(val):>{col_w}}"
        lines.append(row)

    lines.append(sep)
    return "\n".join(lines)


def save_json(payload, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    log(f"→ {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id",     type=int,  default=0)
    parser.add_argument("--layers",     type=int,  nargs="+", default=LAYERS)
    parser.add_argument("--conditions", type=str,  nargs="+", default=CONDITIONS,
                        choices=["base", "b0", "ft"])
    parser.add_argument("--fast",       action="store_true",
                        help="Fewer eval batches for a quick smoke test")
    args = parser.parse_args()

    device   = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    log_path = os.path.join(LOG_DIR, f"gemma_saebench_{ts_file()}.log")
    tee = Tee(log_path)
    sys.stdout = tee

    print("=" * 70, flush=True)
    print("[GEMMA SAEBENCH] base / β=0 / ft — pile-10k core metrics", flush=True)
    print(f"Log        : {log_path}", flush=True)
    print(f"Layers     : {args.layers}", flush=True)
    print(f"Conditions : {args.conditions}", flush=True)
    print(f"Fast       : {args.fast}", flush=True)
    print(f"Device     : {device}", flush=True)
    print(f"Start      : {ts_long()}", flush=True)
    print("=" * 70, flush=True)

    results = run_gemma_saebench(
        layers=args.layers, conditions=args.conditions,
        fast=args.fast, device=device,
    )

    # --- Save JSON ---
    payload = {
        "metadata": {
            "model": "gemma-2-2b", "domain": "toxicity",
            "eval_set": "NeelNanda/pile-10k",
            "layers": args.layers, "conditions": args.conditions,
            "completed_at": ts_long(),
        },
        "results": results,
    }
    save_json(payload, os.path.join(RESULTS, "gemma_saebench.json"))

    # --- Print + save table ---
    table = print_table(results, args.conditions)
    print(f"\n{table}", flush=True)
    txt_path = os.path.join(RESULTS, "gemma_saebench_table.txt")
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
    with open(txt_path, "w") as f:
        f.write(table)
    log(f"→ {txt_path}")

    print(f"\n{'='*70}", flush=True)
    print("[GEMMA SAEBENCH] COMPLETE", flush=True)
    print(f"End : {ts_long()}", flush=True)
    print("=" * 70, flush=True)

    tee.close()
    sys.stdout = tee._stdout


if __name__ == "__main__":
    main()
