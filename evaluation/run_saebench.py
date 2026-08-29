#!/usr/bin/env python3
"""
General SAEBench evaluation for all family/domain combinations.

Runs SAEBench core metrics (CE-loss score, KL score, L0, MSE, CosSim)
on NeelNanda/pile-10k for base / β=0 / ft SAEs.

Covers:
  - gemma / toxicity   (L13, L16, L24, L25)
  - gemma / sentiment  (L22, L23, L24, L25)
  - llama / toxicity   (L16, L17, L18, L19)
  - llama / sentiment  (L16, L17, L18, L19)

Purpose: show ProbeSAE does NOT overfit the domain — general SAE quality
(measured on Pile-10k, orthogonal to fine-tuning domain) is preserved.

Output:
  results/{domain}/{family}_saebench.json
  results/{domain}/{family}_saebench_table.txt
  logs/step4_eval/{family}_{domain}_saebench_{ts}.log

Usage:
  cd /path/to/probesae
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python3 -m evaluation.run_saebench \\
      --family gemma --domain sentiment
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python3 -m evaluation.run_saebench \\
      --family llama --domain toxicity
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python3 -m evaluation.run_saebench \\
      --family llama --domain sentiment
"""

import argparse
import gc
import json
import os
import sys
from copy import deepcopy
from datetime import datetime
from types import SimpleNamespace

import torch
import torch.nn as nn

from sae_bench.evals.core.eval_config import CoreEvalConfig
from sae_bench.evals.core.main import run_evals
from sae_lens import ActivationsStore
from sae_lens.saes.jumprelu_sae import JumpReLUSAE
from sae_lens import SAEConfig
import transformer_lens

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# ---------------------------------------------------------------------------
# Static configuration
# ---------------------------------------------------------------------------

LAYERS = {
    "gemma": {"toxicity": [13, 16, 24, 25], "sentiment": [22, 23, 24, 25]},
    "llama": {"toxicity": [16, 17, 18, 19], "sentiment": [16, 17, 18, 19]},
}

MODEL_NAMES = {
    "gemma": "gemma-2-2b",
    "llama": "meta-llama/Llama-3.1-8B",
}

# β=0 checkpoint naming (B0.0)
B0_PATHS = {
    ("gemma", "toxicity"):  "models/toxicity/gemma/gemma_L{l}_B0.0_N100000_E5.pt",
    ("gemma", "sentiment"): "models/sentiment/gemma/gemma_L{l}_B0.0_N100000_E5.pt",
    ("llama", "toxicity"):  "models/toxicity/llama/llama_L{l}_B0.0_N100000.pt",
    ("llama", "sentiment"): "models/sentiment/llama/llama_L{l}_B0.0_N100000_E3.pt",
}

# ProbeSAE (ft) — beta is layer-specific; map (family, domain, layer) → path
FT_PATHS = {
    # gemma toxicity: B1.0 for L13/L16, same for L24/L25 (from selected_configs)
    ("gemma", "toxicity", 13): "models/toxicity/gemma/gemma_L13_B1.0_N100000.pt",
    ("gemma", "toxicity", 16): "models/toxicity/gemma/gemma_L16_B1.0_N100000.pt",
    ("gemma", "toxicity", 24): "models/toxicity/gemma/gemma_L24_B1.0_N100000.pt",
    ("gemma", "toxicity", 25): "models/toxicity/gemma/gemma_L25_B1.0_N100000.pt",
    # gemma sentiment: beta varies per layer
    ("gemma", "sentiment", 22): "models/sentiment/gemma/gemma_L22_B20.0_N100000_E5.pt",
    ("gemma", "sentiment", 23): "models/sentiment/gemma/gemma_L23_B10.0_N100000_E5.pt",
    ("gemma", "sentiment", 24): "models/sentiment/gemma/gemma_L24_B20.0_N100000_E5.pt",
    ("gemma", "sentiment", 25): "models/sentiment/gemma/gemma_L25_B20.0_N100000_E5.pt",
    # llama toxicity: B1.0 for all
    ("llama", "toxicity", 16): "models/toxicity/llama/llama_L16_B1.0_N100000_E5.pt",
    ("llama", "toxicity", 17): "models/toxicity/llama/llama_L17_B1.0_N100000_E5.pt",
    ("llama", "toxicity", 18): "models/toxicity/llama/llama_L18_B1.0_N100000_E5.pt",
    ("llama", "toxicity", 19): "models/toxicity/llama/llama_L19_B1.0_N100000_E5.pt",
    # llama sentiment: beta varies per layer
    ("llama", "sentiment", 16): "models/sentiment/llama/llama_L16_B10.0_N100000_E5.pt",
    ("llama", "sentiment", 17): "models/sentiment/llama/llama_L17_B1.0_N100000_E5.pt",
    ("llama", "sentiment", 18): "models/sentiment/llama/llama_L18_B1.0_N100000_E5.pt",
    ("llama", "sentiment", 19): "models/sentiment/llama/llama_L19_B1.0_N100000_E5.pt",
}


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._f = open(path, "w", buffering=1)
        self._orig = sys.stdout

    def write(self, d):
        self._orig.write(d)
        self._f.write(d)

    def flush(self):
        self._orig.flush()
        self._f.flush()

    def close(self):
        self._f.close()
        sys.stdout = self._orig


def ts():      return datetime.now().strftime("%H:%M:%S")
def ts_long(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def ts_file(): return datetime.now().strftime("%Y%m%d_%H%M%S")
def log(msg):  print(f"[{ts()}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Gemma SAE loading (JumpReLU)
# ---------------------------------------------------------------------------

def _patch_cfg_for_saebench(sae):
    """Copy metadata fields to cfg top-level so SAEBench can find them."""
    cfg = sae.cfg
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

    hook_name = fields.get("hook_name") or ""
    if "blocks." in hook_name:
        try:
            fields["hook_layer"] = int(hook_name.split(".")[1])
        except (IndexError, ValueError):
            pass

    for k, v in fields.items():
        if not hasattr(cfg, k):
            setattr(cfg, k, v)

    orig = getattr(cfg, "to_dict", None)
    if orig:
        def patched():
            d = orig()
            for k, v in fields.items():
                if k not in d:
                    d[k] = v
            return d
        cfg.to_dict = patched


def load_gemma_base(layer: int) -> JumpReLUSAE:
    """Load GemmaScope base SAE from local checkpoint."""
    path = f"sae_checkpoints/gemma_2b_L{layer}/sae.pt"
    log(f"  [base L{layer}] loading from {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sae = JumpReLUSAE(ckpt["cfg"])
    sae.load_state_dict(ckpt["state_dict"], strict=True)
    _patch_cfg_for_saebench(sae)
    sae.to(dtype=torch.float32)
    sae.eval()
    return sae


def load_gemma_finetuned(path: str, base_sae: JumpReLUSAE, label: str):
    """Load a fine-tuned JumpReLU SAE (b0 or ft) from ProbeSAE checkpoint."""
    if not os.path.exists(path):
        log(f"  ⚠ not found: {path}")
        return None
    log(f"  [{label}] loading from {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    sae_cfg_dict = {**ckpt["sae_cfg"], "architecture": "jumprelu"}
    sae_state = {
        k.replace("sae.", ""): v
        for k, v in ckpt["model_state"].items()
        if k.startswith("sae.")
    }
    new_sae = JumpReLUSAE(SAEConfig.from_dict(sae_cfg_dict))
    new_sae.load_state_dict(sae_state, strict=False)
    # Inherit cfg (hook_name, metadata, etc.) from base
    new_sae.cfg = deepcopy(base_sae.cfg)
    new_sae.to(dtype=torch.float32)
    new_sae.eval()
    return new_sae


# ---------------------------------------------------------------------------
# Llama SAE loading (TopK)
# ---------------------------------------------------------------------------

class _MetadataProxy:
    """Proxy so ActivationsStore.from_sae() can read sae.cfg.metadata.*"""
    def __init__(self, parent_cfg):
        self._cfg = parent_cfg

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._cfg, name, None)

    def get(self, key, default=None):
        return getattr(self._cfg, key, default)


class SAEBenchCompatibleConfig:
    """Minimal cfg object for SAEBench / ActivationsStore compatibility."""
    def __init__(self, hook_name, hook_layer, model_name, d_sae, d_in, k):
        self.hook_name       = hook_name
        self.hook_layer      = hook_layer
        self.hook_head_index = None
        self.model_name      = model_name
        self.d_sae           = d_sae
        self.d_in            = d_in
        self.k               = k
        self.architecture    = "topk"
        self.architecture_str = "topk"
        self.dtype           = "float32"
        self.device          = "cpu"
        self.model_from_pretrained_kwargs = {}
        self.normalize_activations = "none"
        self.reshape_activations   = "none"
        self.context_size    = 128
        self.dataset_path    = "NeelNanda/pile-10k"
        self.prepend_bos     = True
        self.training_tokens = int(1e9)
        self.finetuning_scaling_factor = False
        self.metadata        = _MetadataProxy(self)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if k != "metadata"}


class TopKSAEWrapper(nn.Module):
    """sae_lens-compatible wrapper for TopK SAEs (LlamaScope)."""

    def __init__(self, W_enc, b_enc, W_dec, b_dec, k, cfg):
        super().__init__()
        self.k     = k
        self.W_enc = nn.Parameter(W_enc)   # [d_in, d_sae]
        self.b_enc = nn.Parameter(b_enc)   # [d_sae]
        self.W_dec = nn.Parameter(W_dec)   # [d_sae, d_in]
        self.b_dec = nn.Parameter(b_dec)   # [d_in]
        self.cfg   = cfg
        self.hook_z_reshaping_mode = None

    @property
    def device(self):
        return self.W_enc.device

    def turn_off_forward_pass_hook_z_reshaping(self): pass
    def turn_on_forward_pass_hook_z_reshaping(self):  pass

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x   = x.to(self.W_enc.dtype)
        pre = x @ self.W_enc + self.b_enc
        pre = pre.relu()
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        acts = torch.zeros_like(pre)
        acts.scatter_(-1, idx, vals)
        return acts

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = z.to(self.W_dec.dtype)
        return z @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor):
        z     = self.encode(x)
        x_hat = self.decode(z)
        return SimpleNamespace(feature_acts=z, sae_out=x_hat)


def load_llama_base(layer: int) -> TopKSAEWrapper:
    """Load LlamaScope TopK base SAE from local checkpoint."""
    path = f"sae_checkpoints/llama_8b_L{layer}_LXR/sae.pt"
    log(f"  [base L{layer}] loading from {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd   = ckpt["state_dict"]
    cfg  = ckpt["cfg"]

    # Checkpoint stores [d_sae, d_in]; wrapper needs [d_in, d_sae] for W_enc
    W_enc = sd["encoder.weight"].T.contiguous().float()  # [d_in, d_sae]
    b_enc = sd["encoder.bias"].float()
    W_dec = sd["decoder.weight"].T.contiguous().float()  # [d_sae, d_in]
    b_dec = sd["decoder.bias"].float()

    hook_name = cfg.get("hook_name", f"blocks.{layer}.hook_resid_post")
    sae_cfg = SAEBenchCompatibleConfig(
        hook_name  = hook_name,
        hook_layer = cfg.get("layer", layer),
        model_name = cfg.get("model_name", "meta-llama/Llama-3.1-8B"),
        d_sae      = cfg["d_sae"],
        d_in       = cfg["d_in"],
        k          = cfg["k"],
    )
    return TopKSAEWrapper(W_enc, b_enc, W_dec, b_dec, cfg["k"], sae_cfg)


def load_llama_finetuned(path: str, base_sae: TopKSAEWrapper,
                         label: str) -> TopKSAEWrapper:
    """Load a fine-tuned TopK SAE (b0 or ft) from ProbeSAE checkpoint."""
    if not os.path.exists(path):
        log(f"  ⚠ not found: {path}")
        return None
    log(f"  [{label}] loading from {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd   = ckpt.get("state_dict", ckpt)

    ft_sae = deepcopy(base_sae)
    # Fine-tuned checkpoints use W_enc/b_enc/W_dec/b_dec keys directly
    ft_sae.load_state_dict(sd, strict=True)
    ft_sae.to(dtype=torch.float32)
    ft_sae.eval()
    return ft_sae


# ---------------------------------------------------------------------------
# Eval helpers
# ---------------------------------------------------------------------------

def make_eval_config(fast: bool = False) -> CoreEvalConfig:
    n_recon    = 20 if not fast else 4
    n_sparsity = 10 if not fast else 2
    return CoreEvalConfig(
        n_eval_reconstruction_batches       = n_recon,
        n_eval_sparsity_variance_batches    = n_sparsity,
        batch_size_prompts                  = 4,
        context_size                        = 128,
        dataset                             = "NeelNanda/pile-10k",
        compute_ce_loss                     = True,
        compute_kl                          = True,
        compute_l2_norms                    = True,
        compute_sparsity_metrics            = True,
        compute_variance_metrics            = True,
        compute_featurewise_density_statistics      = False,
        compute_featurewise_weight_based_metrics    = False,
    )


def _flatten_result(raw) -> dict:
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


def eval_sae(tag: str, sae, act_store, model, eval_cfg, device: str) -> dict:
    sae.to(device)
    log(f"  → evaluating {tag}")
    raw    = run_evals(sae=sae, activation_store=act_store,
                       model=model, eval_config=eval_cfg, verbose=False)
    result = _flatten_result(raw)
    sae.cpu()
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

def run_saebench(family: str, domain: str,
                 layers: list, conditions: list,
                 fast: bool, device: str) -> dict:

    model_name = MODEL_NAMES[family]
    log(f"\nLoading {model_name} (bfloat16) ...")
    model = transformer_lens.HookedTransformer.from_pretrained(
        model_name, device=device, dtype=torch.bfloat16
    )
    model.eval()
    log("✓ Model loaded")

    eval_cfg = make_eval_config(fast=fast)
    results  = {}

    for layer in layers:
        log(f"\n{'─'*55}")
        log(f"{family.upper()} {domain} — Layer {layer}")

        # -- Load base SAE (always needed as cfg template) --
        if family == "gemma":
            base_sae = load_gemma_base(layer)
        else:
            base_sae = load_llama_base(layer)

        # Build activation store from base SAE cfg
        base_sae.to(device)
        act_store = ActivationsStore.from_sae(
            model=model, sae=base_sae,
            dataset="NeelNanda/pile-10k",
            streaming=True,
            store_batch_size_prompts=8,
            n_batches_in_buffer=8,
            device=device,
        )
        base_sae.cpu()

        layer_res = {}

        # -- base --
        if "base" in conditions:
            layer_res["base"] = eval_sae(
                f"L{layer}_base", base_sae, act_store, model, eval_cfg, device)

        # -- b0 --
        if "b0" in conditions:
            b0_path = B0_PATHS[(family, domain)].format(l=layer)
            if family == "gemma":
                b0_sae = load_gemma_finetuned(b0_path, base_sae, f"b0 L{layer}")
            else:
                b0_sae = load_llama_finetuned(b0_path, base_sae, f"b0 L{layer}")
            if b0_sae is not None:
                layer_res["b0"] = eval_sae(
                    f"L{layer}_b0", b0_sae, act_store, model, eval_cfg, device)
                del b0_sae

        # -- ft --
        if "ft" in conditions:
            ft_path = FT_PATHS.get((family, domain, layer))
            if ft_path is None:
                log(f"  ⚠ no ft path configured for ({family}, {domain}, L{layer})")
            else:
                if family == "gemma":
                    ft_sae = load_gemma_finetuned(ft_path, base_sae, f"ft L{layer}")
                else:
                    ft_sae = load_llama_finetuned(ft_path, base_sae, f"ft L{layer}")
                if ft_sae is not None:
                    layer_res["ft"] = eval_sae(
                        f"L{layer}_ft", ft_sae, act_store, model, eval_cfg, device)
                    del ft_sae

        # -- gsae (G-SAE conditioned, 25-epoch recipe) --
        if "gsae" in conditions:
            gsae_path = f"models/{domain}/{family}/{family}_L{layer}_GSAE.pt"
            if not os.path.exists(gsae_path):
                log(f"  ⚠ no gsae checkpoint at {gsae_path}")
            else:
                if family == "gemma":
                    gsae_sae = load_gemma_finetuned(gsae_path, base_sae, f"gsae L{layer}")
                else:
                    gsae_sae = load_llama_finetuned(gsae_path, base_sae, f"gsae L{layer}")
                if gsae_sae is not None:
                    layer_res["gsae"] = eval_sae(
                        f"L{layer}_gsae", gsae_sae, act_store, model, eval_cfg, device)
                    del gsae_sae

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
    ("l0",                        "L0",       "{:.1f}"),
    ("ce_loss_score",             "CE",       "{:.4f}"),
    ("kl_div_score",              "KL",       "{:.4f}"),
    ("explained_variance_legacy", "ExplVar",  "{:.4f}"),
    ("mse",                       "MSE",      "{:.4f}"),
    ("cossim",                    "CosSim",   "{:.4f}"),
    ("l2_ratio",                  "L2Ratio",  "{:.4f}"),
]


def make_table(results: dict, family: str, domain: str, conditions: list) -> str:
    col_w = 9
    header = f"{'Layer':>7}"
    for cond in conditions:
        for _, label, _ in METRICS_DISPLAY:
            header += f"  {(label+'/'+cond):>{col_w}}"

    sep   = "=" * len(header)
    lines = [sep,
             f"{family.upper()} {domain} — SAEBench base / β=0 / ft on pile-10k",
             sep, header, "-" * len(header)]

    for layer_key in sorted(results, key=int):
        row = f"L{layer_key:>5}"
        conds = results[layer_key]
        for cond in conditions:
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


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family",     required=True, choices=["gemma", "llama"])
    parser.add_argument("--domain",     required=True, choices=["toxicity", "sentiment"])
    parser.add_argument("--gpu_id",     type=int,  default=0)
    parser.add_argument("--layers",     type=int,  nargs="+", default=None)
    parser.add_argument("--conditions", type=str,  nargs="+",
                        default=["base", "b0", "ft"],
                        choices=["base", "b0", "ft", "gsae"])
    parser.add_argument("--fast",       action="store_true",
                        help="Fewer eval batches — smoke test only")
    parser.add_argument("--out_tag",    type=str, default="",
                        help="Suffix for output json/txt (e.g. 'gsae' → "
                             "{family}_saebench_gsae.json); keeps base runs intact.")
    args = parser.parse_args()

    device    = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    layers    = args.layers or LAYERS[args.family][args.domain]
    log_dir   = "logs/step4_eval"
    log_path  = os.path.join(log_dir, f"{args.family}_{args.domain}_saebench_{ts_file()}.log")
    out_dir   = f"results/{args.domain}"
    tag       = f"_{args.out_tag}" if args.out_tag else ""
    json_path = os.path.join(out_dir, f"{args.family}_saebench{tag}.json")
    txt_path  = os.path.join(out_dir, f"{args.family}_saebench{tag}_table.txt")

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    tee = Tee(log_path)
    sys.stdout = tee

    print("=" * 70, flush=True)
    print(f"[SAEBENCH] {args.family.upper()} / {args.domain} — pile-10k core metrics",
          flush=True)
    print(f"Log        : {log_path}",         flush=True)
    print(f"Layers     : {layers}",            flush=True)
    print(f"Conditions : {args.conditions}",   flush=True)
    print(f"Fast       : {args.fast}",         flush=True)
    print(f"Device     : {device}",            flush=True)
    print(f"Start      : {ts_long()}",         flush=True)
    print("=" * 70, flush=True)

    # Resume: load existing partial results
    if os.path.exists(json_path):
        with open(json_path) as f:
            existing = json.load(f)
        existing_results = existing.get("results", {})
        completed = set(existing_results.keys())
        log(f"Resuming — already done: layers {sorted(completed)}")
    else:
        existing_results = {}
        completed        = set()

    # Skip already-completed layers
    pending = [l for l in layers if str(l) not in completed]
    if not pending:
        log("All layers already completed — nothing to do.")
        tee.close()
        return

    log(f"Pending layers: {pending}")
    new_results = run_saebench(
        family=args.family, domain=args.domain,
        layers=pending, conditions=args.conditions,
        fast=args.fast, device=device,
    )

    # Merge and save
    all_results = {**existing_results, **new_results}
    payload = {
        "metadata": {
            "model":       MODEL_NAMES[args.family],
            "domain":      args.domain,
            "eval_set":    "NeelNanda/pile-10k",
            "layers":      layers,
            "conditions":  args.conditions,
            "completed_at": ts_long(),
        },
        "results": all_results,
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    log(f"→ {json_path}")

    table = make_table(all_results, args.family, args.domain, args.conditions)
    print(f"\n{table}", flush=True)
    with open(txt_path, "w") as f:
        f.write(table)
    log(f"→ {txt_path}")

    print(f"\n{'='*70}", flush=True)
    print(f"[SAEBENCH] {args.family.upper()} / {args.domain} COMPLETE", flush=True)
    print(f"End : {ts_long()}", flush=True)
    print("=" * 70, flush=True)

    tee.close()


if __name__ == "__main__":
    main()
