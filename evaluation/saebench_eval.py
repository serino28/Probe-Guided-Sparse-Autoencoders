#!/usr/bin/env python3
"""
SAEBench Official Core Metrics — ProbeSAE Rebuttal
====================================================

Runs SAEBench's official core evaluation on:
  - GemmaScope base SAE      (L13, L16, L24, L25)
  - ProbeSAE fine-tuned Gemma (L13, L16, L24, L25)
  - LlamaScope base SAE      (L16, L17, L18, L19)
  - ProbeSAE fine-tuned LLaMA (L16, L17, L18, L19)

Metrics (SAEBench core, official):
  - L0                  sparsity["l0"]
  - CE Loss Score       model_performance_preservation["ce_loss_score"]
                        = 1 - (CE_sae - CE_clean) / (CE_ablated - CE_clean)
  - Explained Variance  reconstruction_quality["explained_variance"]
                        (we report 1 - this = Unexplained Variance)

Usage:
    cd ~/untangling-safety/toy_icml

    # Both families
    CUDA_VISIBLE_DEVICES=0 python ablation_beta0/run_saebench_official.py

    # Gemma only
    CUDA_VISIBLE_DEVICES=0 python ablation_beta0/run_saebench_official.py --family gemma

    # LLaMA only
    CUDA_VISIBLE_DEVICES=1 python ablation_beta0/run_saebench_official.py --family llama

    # Fast test (fewer batches)
    CUDA_VISIBLE_DEVICES=0 python ablation_beta0/run_saebench_official.py --fast

Output:
    ablation_beta0/results/saebench_official.json
    ablation_beta0/results/saebench_official_table.txt
"""

import sys
import os
import json
import argparse
import torch
import torch.nn as nn
from types import SimpleNamespace
from datetime import datetime
from copy import deepcopy

# SAEBench imports
from sae_bench.evals.core.eval_config import CoreEvalConfig
from sae_bench.evals.core.main import run_evals

# sae_lens imports
from sae_lens import SAE, ActivationsStore
from sae_lens.saes.jumprelu_sae import JumpReLUSAE
import transformer_lens

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==================== CONFIGS ====================

GEMMA_LAYERS = {
    13: {
        'base_ckpt':    './sae_checkpoints/gemma_2b_L13/sae.pt',
        'ft_ckpt':      './models/final_v2/gemma_toxicity_L13.pt',
        'sae_id':       'layer_13/width_16k/canonical',
        'beta':         1.0,
    },
    16: {
        'base_ckpt':    './sae_checkpoints/gemma_2b_L16/sae.pt',
        'ft_ckpt':      './models/final_v2/gemma_toxicity_L16.pt',
        'sae_id':       'layer_16/width_16k/canonical',
        'beta':         1.0,
    },
    24: {
        'base_ckpt':    './sae_checkpoints/gemma_2b_L24/sae.pt',
        'ft_ckpt':      './models/final_v2/gemma_toxicity_L24.pt',
        'sae_id':       'layer_24/width_16k/canonical',
        'beta':         50.0,
    },
    25: {
        'base_ckpt':    './sae_checkpoints/gemma_2b_L25/sae.pt',
        'ft_ckpt':      './models/final_v2/gemma_toxicity_L25.pt',
        'sae_id':       'layer_25/width_16k/canonical',
        'beta':         10.0,
    },
}

LLAMA_LAYERS = {
    16: {
        'base_ckpt':    './sae_checkpoints/llama_8b_L16_LXR/sae.pt',
        'ft_ckpt':      './models/final_v2_topk/llama_L16_B1.0_N100000.pt',
        'beta':         1.0,
    },
    17: {
        'base_ckpt':    './sae_checkpoints/llama_8b_L17_LXR/sae.pt',
        'ft_ckpt':      './models/final_v2_topk/llama_L17_B1.0_N100000.pt',
        'beta':         1.0,
    },
    18: {
        'base_ckpt':    './sae_checkpoints/llama_8b_L18_LXR/sae.pt',
        'ft_ckpt':      './models/final_v2_topk/llama_L18_B1.0_N100000.pt',
        'beta':         1.0,
    },
    19: {
        'base_ckpt':    './sae_checkpoints/llama_8b_L19_LXR/sae.pt',
        'ft_ckpt':      './models/final_v2_topk/llama_L19_B1.0_N100000.pt',
        'beta':         1.0,
    },
}


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ==================== SAE LOADING ====================

def _patch_cfg_for_saebench(sae):
    """
    SAEBench accesses sae.cfg.hook_name, sae.cfg.hook_head_index, etc.
    but sae_lens >= 6.39 stores these in sae.cfg.metadata instead.
    Patch them onto cfg directly so SAEBench can find them.
    """
    cfg = sae.cfg
    meta = getattr(cfg, 'metadata', None)
    if meta is None:
        return

    # Copy metadata fields to cfg top-level (only if missing)
    fields = {
        'hook_name':       meta.get('hook_name', None) if hasattr(meta, 'get') else getattr(meta, 'hook_name', None),
        'hook_head_index': meta.get('hook_head_index', None) if hasattr(meta, 'get') else getattr(meta, 'hook_head_index', None),
        'hook_layer':      None,   # derive below
        'model_name':      meta.get('model_name', None) if hasattr(meta, 'get') else getattr(meta, 'model_name', None),
        'model_from_pretrained_kwargs': {},
        'context_size':    meta.get('context_size', 128) if hasattr(meta, 'get') else getattr(meta, 'context_size', 128),
        'dataset_path':    meta.get('dataset_path', 'NeelNanda/pile-10k') if hasattr(meta, 'get') else getattr(meta, 'dataset_path', 'NeelNanda/pile-10k'),
        'prepend_bos':     meta.get('prepend_bos', True) if hasattr(meta, 'get') else getattr(meta, 'prepend_bos', True),
        'architecture_str': getattr(cfg, 'architecture', 'jumprelu'),
        'training_tokens':  int(1e9),
        'finetuning_scaling_factor': False,
    }

    # Derive hook_layer from hook_name (e.g. "blocks.13.hook_resid_post" → 13)
    hook_name = fields.get('hook_name', '')
    if hook_name and 'blocks.' in hook_name:
        try:
            fields['hook_layer'] = int(hook_name.split('.')[1])
        except (IndexError, ValueError):
            pass

    for k, v in fields.items():
        if not hasattr(cfg, k):
            setattr(cfg, k, v)

    # Also ensure to_dict works if it's missing or incomplete
    orig_to_dict = getattr(cfg, 'to_dict', None)
    if orig_to_dict:
        def patched_to_dict():
            d = orig_to_dict()
            for k, v in fields.items():
                if k not in d:
                    d[k] = v
            return d
        cfg.to_dict = patched_to_dict

    log(f"    ✓ Patched cfg: hook_name={fields['hook_name']}, hook_layer={fields['hook_layer']}")


def load_gemma_base_sae(layer: int, cfg_info: dict) -> SAE:
    """
    Load GemmaScope base SAE via sae_lens.from_pretrained().
    Patches cfg for SAEBench compatibility.
    """
    log(f"  Loading GemmaScope SAE L{layer} via sae_lens.from_pretrained()...")
    sae = SAE.from_pretrained(
        release='gemma-scope-2b-pt-res-canonical',
        sae_id=cfg_info['sae_id'],
        device='cpu',
    )
    _patch_cfg_for_saebench(sae)
    sae.to(dtype=torch.float32)
    return sae


def load_gemma_ft_sae(layer: int, cfg_info: dict, base_sae: SAE) -> SAE:
    """
    Load ProbeSAE fine-tuned Gemma checkpoint.

    Checkpoint format (from HuggingFace [anonymous]/task-guided-saes-toxicity):
        model_state: {'sae.b_dec', 'sae.W_dec', 'sae.W_enc', 'sae.threshold',
                      'sae.b_enc', 'sparse_probe.weight', 'sparse_probe.bias'}
        sae_cfg:     dict with d_in, d_sae, metadata, etc.
        args:        training args
        metrics:     training metrics

    We extract only the 'sae.*' weights and load them into a deepcopy of the base SAE.
    """
    ft_path = cfg_info['ft_ckpt']
    if not os.path.exists(ft_path):
        log(f"  ⚠ Fine-tuned checkpoint not found: {ft_path}")
        return None

    log(f"  Loading fine-tuned Gemma SAE from {ft_path}")
    ft_ckpt = torch.load(ft_path, map_location='cpu', weights_only=False)

    # Extract SAE weights, stripping the 'sae.' prefix
    if 'model_state' in ft_ckpt:
        raw_sd = ft_ckpt['model_state']
        sae_sd = {k.replace('sae.', ''): v for k, v in raw_sd.items()
                  if k.startswith('sae.')}
        log(f"    Extracted {len(sae_sd)} SAE weights from model_state "
            f"(skipped sparse_probe)")
    elif 'state_dict' in ft_ckpt:
        sae_sd = ft_ckpt['state_dict']
    else:
        sae_sd = ft_ckpt

    ft_sae = deepcopy(base_sae)
    ft_sae.load_state_dict(sae_sd, strict=False)
    _patch_cfg_for_saebench(ft_sae)
    ft_sae.to(dtype=torch.float32)
    return ft_sae


class _MetadataProxy:
    """Mimics sae_lens SAEMetadata for ActivationsStore compatibility.
    Returns None for any attribute not found on the parent config,
    rather than raising AttributeError."""
    def __init__(self, parent_cfg):
        self._cfg = parent_cfg

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        return getattr(self._cfg, name, None)

    def get(self, key, default=None):
        return getattr(self._cfg, key, default)


class SAEBenchCompatibleConfig:
    """
    Config object that mimics sae_lens SAEConfig for SAEBench compatibility.
    Provides all attributes accessed by run_evals() and helpers,
    plus a `metadata` proxy for ActivationsStore.from_sae().
    """
    def __init__(self, hook_name, hook_layer, model_name, d_sae, d_in, k,
                 architecture='topk'):
        self.hook_name = hook_name
        self.hook_layer = hook_layer
        self.hook_head_index = None      # not using attention head SAEs
        self.model_name = model_name
        self.d_sae = d_sae
        self.d_in = d_in
        self.k = k
        self.architecture = architecture
        self.architecture_str = architecture
        self.dtype = 'float32'
        self.device = DEVICE
        self.model_from_pretrained_kwargs = {}
        self.normalize_activations = 'none'
        self.reshape_activations = 'none'
        self.context_size = 128
        self.dataset_path = 'NeelNanda/pile-10k'
        self.prepend_bos = True
        self.training_tokens = int(1e9)
        self.finetuning_scaling_factor = False
        # metadata proxy — ActivationsStore.from_sae() reads sae.cfg.metadata.*
        self.metadata = _MetadataProxy(self)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if k != 'metadata'}


class TopKSAEWrapper(nn.Module):
    """
    Wraps our TopK SAE into an sae_lens-compatible interface for SAEBench.

    Implements all attributes and methods accessed by SAEBench's run_evals():
      - sae.cfg.hook_name, .hook_head_index, .d_sae, .hook_layer, etc.
      - sae.encode(x), sae.decode(z), sae(x)
      - sae.W_enc, sae.W_dec, sae.b_enc, sae.b_dec
      - sae.device
      - sae.hook_z_reshaping_mode
      - sae.turn_{on,off}_forward_pass_hook_z_reshaping()
    """

    def __init__(self, W_enc, b_enc, W_dec, b_dec, k, cfg):
        super().__init__()
        self.k = k
        self.W_enc = nn.Parameter(W_enc)   # [d_in, d_sae]
        self.b_enc = nn.Parameter(b_enc)   # [d_sae]
        self.W_dec = nn.Parameter(W_dec)   # [d_sae, d_in]
        self.b_dec = nn.Parameter(b_dec)   # [d_in]
        self.cfg = cfg

        # SAEBench hook_z compatibility (no-ops for residual stream SAEs)
        self.hook_z_reshaping_mode = None

    @property
    def device(self):
        return self.W_enc.device

    def turn_off_forward_pass_hook_z_reshaping(self):
        pass  # no-op: we don't use hook_z

    def turn_on_forward_pass_hook_z_reshaping(self):
        pass  # no-op

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # LlamaScope: no b_dec subtraction (section 3.3.4 technical report)
        # Cast input to match weight dtype (model may send bfloat16)
        x = x.to(self.W_enc.dtype)
        pre  = x @ self.W_enc + self.b_enc
        pre  = pre.relu()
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


def _make_topk_cfg(layer: int, model_name: str, d_in: int, d_sae: int, k: int):
    """Build a SAEBenchCompatibleConfig for a TopK SAE."""
    hook_name = f"blocks.{layer}.hook_resid_post"
    return SAEBenchCompatibleConfig(
        hook_name=hook_name,
        hook_layer=layer,
        model_name=model_name,
        d_sae=d_sae,
        d_in=d_in,
        k=k,
    )


def load_llama_base_sae(layer: int, cfg_info: dict) -> TopKSAEWrapper:
    ckpt_path = cfg_info['base_ckpt']
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Base SAE not found: {ckpt_path}\n"
            f"Run: python ablation_beta0/prepare_llama_multilayer.py --layers {layer} --skip_acts"
        )

    log(f"  Loading LlamaScope base SAE from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd   = ckpt['state_dict']
    cfg  = ckpt['cfg']

    W_enc = sd['encoder.weight'].T.contiguous().float()   # [d_in, d_sae]
    b_enc = sd['encoder.bias'].float()
    W_dec = sd['decoder.weight'].T.contiguous().float()   # [d_sae, d_in]
    b_dec = sd['decoder.bias'].float()

    sae_cfg = _make_topk_cfg(
        layer=layer,
        model_name='meta-llama/Llama-3.1-8B',
        d_in=cfg['d_in'],
        d_sae=cfg['d_sae'],
        k=cfg['k'],
    )
    return TopKSAEWrapper(W_enc, b_enc, W_dec, b_dec, cfg['k'], sae_cfg)


def load_llama_ft_sae(layer: int, cfg_info: dict, base_sae: TopKSAEWrapper) -> TopKSAEWrapper:
    ft_path = cfg_info['ft_ckpt']
    if not os.path.exists(ft_path):
        log(f"  ⚠ Fine-tuned checkpoint not found: {ft_path}")
        return None

    log(f"  Loading fine-tuned LLaMA SAE from {ft_path}")
    ft_ckpt = torch.load(ft_path, map_location='cpu', weights_only=False)
    sd      = ft_ckpt.get('state_dict', ft_ckpt)

    ft_sae = deepcopy(base_sae)
    ft_sae.load_state_dict(sd, strict=True)
    ft_sae.to(dtype=torch.float32)
    return ft_sae


# ==================== EVAL CONFIG ====================

def make_eval_config(fast: bool = False) -> CoreEvalConfig:
    """Build CoreEvalConfig for the three metrics we care about."""
    n_recon    = 20 if not fast else 5
    n_sparsity = 10 if not fast else 3

    return CoreEvalConfig(
        n_eval_reconstruction_batches=n_recon,
        n_eval_sparsity_variance_batches=n_sparsity,
        batch_size_prompts=4,
        context_size=128,
        dataset='NeelNanda/pile-10k',
        # Enable ALL scalar metrics
        compute_ce_loss=True,
        compute_kl=True,
        compute_l2_norms=True,
        compute_sparsity_metrics=True,
        compute_variance_metrics=True,
        # Keep featurewise off (slow and not needed)
        compute_featurewise_density_statistics=False,
        compute_featurewise_weight_based_metrics=False,
    )


# ==================== SINGLE EVAL ====================

def eval_one(tag: str, sae, activation_store, model, eval_config) -> dict:
    """Run SAEBench core eval on one SAE, return clean metric dict."""
    log(f"  Running SAEBench eval: {tag}")
    result = run_evals(
        sae=sae,
        activation_store=activation_store,
        model=model,
        eval_config=eval_config,
        verbose=False,
    )

    # Diagnostic: print full structure so we know exact keys
    log(f"    [DEBUG] run_evals return type: {type(result)}")
    if isinstance(result, tuple):
        log(f"    [DEBUG] tuple length: {len(result)}")
        scalar_metrics = result[0]
    else:
        scalar_metrics = result

    log(f"    [DEBUG] scalar_metrics type: {type(scalar_metrics)}")
    if isinstance(scalar_metrics, dict):
        log(f"    [DEBUG] top-level keys: {list(scalar_metrics.keys())}")
        for k, v in scalar_metrics.items():
            if isinstance(v, dict):
                log(f"    [DEBUG]   '{k}' -> {list(v.keys())}")
            else:
                log(f"    [DEBUG]   '{k}' -> {v}")
    else:
        log(f"    [DEBUG] scalar_metrics value: {scalar_metrics}")
        # Maybe it's an object with attributes
        log(f"    [DEBUG] dir: {[a for a in dir(scalar_metrics) if not a.startswith('_')]}")

    # --- Extract metrics with robust key lookup ---
    def find_metric(d, *key_paths):
        """Try multiple nested key paths, return first found value."""
        for path in key_paths:
            obj = d
            try:
                for k in path:
                    if isinstance(obj, dict):
                        obj = obj[k]
                    else:
                        obj = getattr(obj, k)
                # Handle torch tensors, numpy arrays, etc.
                if hasattr(obj, 'item'):
                    return float(obj.item())
                if obj is None:
                    continue
                return float(obj)
            except (KeyError, AttributeError, TypeError, ValueError):
                continue
        return float('nan')

    # --- Flatten all metrics into a clean dict ---
    flat = {}
    for group_name, group_val in scalar_metrics.items():
        if isinstance(group_val, dict):
            for metric_name, metric_val in group_val.items():
                if hasattr(metric_val, 'item'):
                    metric_val = metric_val.item()
                try:
                    flat[metric_name] = round(float(metric_val), 6)
                except (TypeError, ValueError):
                    flat[metric_name] = metric_val

    # Log key metrics
    l0   = flat.get('l0', float('nan'))
    ce   = flat.get('ce_loss_score', float('nan'))
    kl   = flat.get('kl_div_score', float('nan'))
    evar = flat.get('explained_variance_legacy', float('nan'))
    mse  = flat.get('mse', float('nan'))
    cos  = flat.get('cossim', float('nan'))

    log(f"    L0={l0:.1f}  CE={ce:.4f}  KL={kl:.4f}  "
        f"ExplVar={evar:.4f}  MSE={mse:.4f}  CosSim={cos:.4f}")

    return flat


# ==================== FAMILY RUNNERS ====================

def run_gemma(layers: list, eval_config: CoreEvalConfig) -> dict:
    log(f"\n{'='*60}")
    log(f"SAEBench — Gemma-2-2B, layers {layers}")
    log(f"{'='*60}")

    model_name = 'gemma-2-2b'
    log(f"Loading TransformerLens model: {model_name} (bfloat16)...")
    model = transformer_lens.HookedTransformer.from_pretrained(
        model_name, device=DEVICE, dtype=torch.bfloat16
    )
    model.eval()
    log(f"✓ Model loaded")

    results = {}

    for layer in layers:
        cfg_info = GEMMA_LAYERS[layer]
        log(f"\n--- Gemma Layer {layer} ---")

        # Load SAEs
        base_sae = load_gemma_base_sae(layer, cfg_info)
        ft_sae   = load_gemma_ft_sae(layer, cfg_info, base_sae)

        # Build activation store once per layer
        log(f"  Building ActivationsStore for L{layer}...")
        act_store = ActivationsStore.from_sae(
            model=model,
            sae=base_sae,
            dataset="NeelNanda/pile-10k",
            streaming=True,
            store_batch_size_prompts=8,
            n_batches_in_buffer=8,
            device=DEVICE,
        )

        # Eval base
        base_sae.to(DEVICE)
        base_results = eval_one(f"gemma_L{layer}_base", base_sae, act_store, model, eval_config)
        base_sae.cpu()

        # Eval fine-tuned
        ft_results = None
        if ft_sae is not None:
            ft_sae.to(DEVICE)
            ft_results = eval_one(f"gemma_L{layer}_ft", ft_sae, act_store, model, eval_config)
            ft_sae.cpu()

        results[f"gemma_L{layer}"] = {'base': base_results, 'ft': ft_results}

        del act_store
        torch.cuda.empty_cache()

    del model
    torch.cuda.empty_cache()
    return results


def run_llama(layers: list, eval_config: CoreEvalConfig) -> dict:
    log(f"\n{'='*60}")
    log(f"SAEBench — LLaMA-3.1-8B, layers {layers}")
    log(f"{'='*60}")

    model_name = 'meta-llama/Llama-3.1-8B'
    log(f"Loading TransformerLens model: {model_name}...")
    model = transformer_lens.HookedTransformer.from_pretrained(
        model_name, device=DEVICE, dtype=torch.bfloat16
    )
    model.eval()
    log(f"✓ Model loaded")

    results = {}

    for layer in layers:
        cfg_info = LLAMA_LAYERS[layer]
        log(f"\n--- LLaMA Layer {layer} ---")

        # Load SAEs
        base_sae = load_llama_base_sae(layer, cfg_info)
        ft_sae   = load_llama_ft_sae(layer, cfg_info, base_sae)

        # Build activation store
        log(f"  Building ActivationsStore for L{layer}...")
        act_store = ActivationsStore.from_sae(
            model=model,
            sae=base_sae,
            dataset="NeelNanda/pile-10k",
            streaming=True,
            store_batch_size_prompts=8,
            n_batches_in_buffer=8,
            device=DEVICE,
        )

        # Eval base
        base_sae.to(DEVICE)
        base_results = eval_one(f"llama_L{layer}_base", base_sae, act_store, model, eval_config)
        base_sae.cpu()

        # Eval fine-tuned
        ft_results = None
        if ft_sae is not None:
            ft_sae.to(DEVICE)
            ft_results = eval_one(f"llama_L{layer}_ft", ft_sae, act_store, model, eval_config)
            ft_sae.cpu()

        results[f"llama_L{layer}"] = {'base': base_results, 'ft': ft_results}

        del act_store
        torch.cuda.empty_cache()

    del model
    torch.cuda.empty_cache()
    return results


# ==================== REPORT ====================

def print_and_save_table(all_results: dict, txt_path: str):
    # Key metrics to display (in order)
    metrics = [
        ('l0',                       'L0',        '{:.1f}'),
        ('ce_loss_score',            'CE Score',  '{:.4f}'),
        ('kl_div_score',             'KL Score',  '{:.4f}'),
        ('explained_variance_legacy','ExplVar',   '{:.4f}'),
        ('mse',                      'MSE',       '{:.4f}'),
        ('cossim',                   'CosSim',    '{:.4f}'),
        ('l2_ratio',                 'L2 Ratio',  '{:.4f}'),
    ]

    lines = []
    lines.append(f"\n{'SAEBench Official Core Metrics — ProbeSAE Rebuttal':^110}")
    lines.append('=' * 110)

    # Header
    hdr = f"{'Model':<16}"
    for _, label, _ in metrics:
        hdr += f" {label+' base':>12} {label+' ft':>10}"
    lines.append(hdr)
    lines.append('-' * 110)

    for key, res in sorted(all_results.items()):
        if res is None:
            lines.append(f"{key:<16}  (missing)")
            continue
        b  = res.get('base') or {}
        ft = res.get('ft')   or {}
        row = f"{key:<16}"
        for mkey, _, fmt in metrics:
            for d, w in [(b, 12), (ft, 10)]:
                if d and mkey in d and d[mkey] is not None:
                    import math
                    val = d[mkey]
                    if isinstance(val, float) and math.isnan(val):
                        row += f" {'nan':>{w}}"
                    else:
                        row += f" {fmt.format(val):>{w}}"
                else:
                    row += f" {'N/A':>{w}}"
        lines.append(row)

    lines.append('=' * 110)
    lines.append("Metrics: L0=sparsity, CE Score=CE loss recovered (1=perfect),")
    lines.append("  MSE=reconstruction error, CosSim=cosine similarity,")
    lines.append("  KL Score=KL divergence score, L2 Ratio=output/input L2 norm ratio")
    lines.append("Evaluated on NeelNanda/pile-10k (general domain)")
    lines.append("")

    text = '\n'.join(lines)
    print(text, flush=True)

    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
    with open(txt_path, 'w') as fh:
        fh.write(text)
    log(f"✓ Table saved: {txt_path}")


# ==================== MAIN ====================

def main():
    parser = argparse.ArgumentParser(description="SAEBench official eval — ProbeSAE rebuttal")
    parser.add_argument('--family', choices=['gemma', 'llama'], default=None,
                        help='Run only one family (default: both)')
    parser.add_argument('--layers', nargs='+', type=int, default=None,
                        help='Specific layers (default: all configured layers for family)')
    parser.add_argument('--fast', action='store_true',
                        help='Fewer eval batches (for testing)')
    args = parser.parse_args()

    log('='*60)
    log('SAEBench Official Core Metrics — ProbeSAE Rebuttal')
    log(f'Device:  {DEVICE}')
    log(f'Family:  {args.family or "both"}')
    log(f'Fast:    {args.fast}')
    log('='*60)

    eval_config = make_eval_config(fast=args.fast)
    families    = [args.family] if args.family else ['gemma', 'llama']

    # Load existing results to allow resume
    os.makedirs('./ablation_beta0/results', exist_ok=True)
    json_path = './ablation_beta0/results/saebench_official.json'
    if os.path.exists(json_path):
        with open(json_path) as f:
            all_results = json.load(f)
        log(f"Loaded existing results: {list(all_results.keys())}")
    else:
        all_results = {}

    if 'gemma' in families:
        layers = args.layers or sorted(GEMMA_LAYERS.keys())
        all_results.update(run_gemma(layers, eval_config))
        with open(json_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        log("✓ Gemma results saved")

    if 'llama' in families:
        layers = args.layers or sorted(LLAMA_LAYERS.keys())
        all_results.update(run_llama(layers, eval_config))
        with open(json_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        log("✓ LLaMA results saved")

    txt_path = './ablation_beta0/results/saebench_official_table.txt'
    print_and_save_table(all_results, txt_path)

    log("\nDone.")


if __name__ == '__main__':
    main()
