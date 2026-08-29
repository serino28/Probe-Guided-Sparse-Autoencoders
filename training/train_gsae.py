"""
G-SAE conditioned fine-tuning — matched-conditions baseline for the rebuttal
comparison against ProbeSAE.

Fine-tunes the SAME base SAE (GemmaScope JumpReLU / LlamaScope TopK) on the SAME
data, layers, epochs, lr and batch size as our ProbeSAE / β=0 runs, swapping ONLY
the classification term for G-SAE's conditioning loss (BCE on the reserved
pre-activation latent 0; see probesae/models/gsae_conditioned.py). The resulting
checkpoint is stored in the same format as our SAE checkpoints so every existing
evaluation script can load it unchanged.

Matched config (identical across all 16 cells, read from the ProbeSAE checkpoints):
    train_samples=100000, epochs=5, lr=5e-5, batch=32 (gemma) / 16 (llama).

Usage:
    python -m training.train_gsae --family gemma --domain toxicity --layer 13 \
        --gpu_id 0 --ckpt_path models/toxicity/gemma/gemma_L13_GSAE.pt
"""
import argparse
import json
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from probesae.models.load_sae import load_sae
from probesae.models.gsae_conditioned import GSAEConditionedSAE
from probesae.eval_utils import (
    compute_l0, compute_mse, compute_r2,
    eval_probe_auroc, get_reconstructions, get_z_sparse,
)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ts():
    return datetime.now().strftime("%H:%M:%S")


# Per-cell data layout and base-SAE path.
def cell_config(family, domain, layer):
    if domain == "toxicity":
        data_dir, prefix, test_split = f"data_raw/{family}", family, "test_rest"
    else:
        data_dir, prefix, test_split = f"data_raw/sentiment_{family}", "sentiment", "test"
    if family == "llama":
        base = f"sae_checkpoints/llama_8b_L{layer}_LXR/sae.pt"
        batch = 16
    else:
        base = f"sae_checkpoints/gemma_2b_L{layer}/sae.pt"
        batch = 32
    return {"data_dir": data_dir, "prefix": prefix, "test_split": test_split,
            "base": base, "batch": batch, "lr": 5e-5,
            "train_samples": 100000, "epochs": 5}


def load_split(data_dir, prefix, name, layer):
    path = os.path.join(data_dir, f"{prefix}_{name}_L{layer}.pt")
    d = torch.load(path, map_location="cpu", weights_only=False)
    return d["activations"].float(), d["labels"].float()


def save_checkpoint(model, family, layer, ckpt_path, args_dict, metrics):
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    if family == "llama":
        payload = {
            "cfg": {"d_in": model.sae.W_enc.shape[0],
                    "d_sae": model.sae.W_enc.shape[1],
                    "k": model.sae.k, "architecture": "topk"},
            "state_dict": model.sae.state_dict(),
            "args": args_dict, "metrics": metrics,
        }
    else:
        cfg = model.sae.cfg
        payload = {
            "sae_cfg": cfg.to_dict() if hasattr(cfg, "to_dict") else vars(cfg),
            "model_state": model.state_dict(),   # keys are sae.* (no probe head)
            "args": args_dict, "metrics": metrics,
        }
    torch.save(payload, ckpt_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--family", choices=["gemma", "llama"], required=True)
    p.add_argument("--domain", choices=["toxicity", "sentiment"], required=True)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--gpu_id", type=int, default=0)
    p.add_argument("--cond_weight", type=float, default=1.0,
                   help="G-SAE conditioning weight (their default = 1.0).")
    p.add_argument("--epochs", type=int, default=None,
                   help="Override training epochs (default: matched to ProbeSAE = 5).")
    p.add_argument("--lr", type=float, default=None,
                   help="Override learning rate (default: matched to ProbeSAE = 5e-5).")
    p.add_argument("--milestones", type=int, nargs="+", default=None,
                   help="Epochs at which to save intermediate checkpoints.")
    p.add_argument("--ckpt_path", type=str, default=None)
    args = p.parse_args()

    cfg = cell_config(args.family, args.domain, args.layer)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.lr is not None:
        cfg["lr"] = args.lr
    device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    print(f"[{ts()}] START G-SAE: {args.family}/{args.domain} L{args.layer} "
          f"cond_w={args.cond_weight} device={device}", flush=True)

    X_probe, Y_probe = load_split(cfg["data_dir"], cfg["prefix"], "probe_8k", args.layer)
    X_tune,  Y_tune  = load_split(cfg["data_dir"], cfg["prefix"], "tuning_100k", args.layer)
    X_test,  Y_test  = load_split(cfg["data_dir"], cfg["prefix"], cfg["test_split"], args.layer)
    X_ft, Y_ft = X_tune[:cfg["train_samples"]], Y_tune[:cfg["train_samples"]]
    print(f"[{ts()}] Data: probe={len(X_probe)} ft={len(X_ft)} test={len(X_test)}", flush=True)

    sae = load_sae(args.family, args.layer, cfg["base"]).to(device)
    model = GSAEConditionedSAE(sae, cond_weight=args.cond_weight,
                               n_reserved=1, reserved_start=0).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    loader = DataLoader(TensorDataset(X_ft, Y_ft), batch_size=cfg["batch"], shuffle=True)

    milestones = set(args.milestones or [])
    model.train()
    for epoch in range(cfg["epochs"]):
        tot = rec = cnd = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb, yb)
            out["loss_internal"].backward()
            optimizer.step()
            tot += out["loss_internal"].item()
            rec += out["loss_recon"]; cnd += out["loss_cond"]
        n = len(loader)
        print(f"[{ts()}] Epoch {epoch+1}/{cfg['epochs']} "
              f"loss={tot/n:.4f} recon={rec/n:.4f} cond={cnd/n:.4f}", flush=True)

        # Milestone checkpoints (to watch the gap trajectory without waiting for the end)
        if (epoch + 1) in milestones and args.ckpt_path:
            stem, ext = os.path.splitext(args.ckpt_path)
            mpath = f"{stem}_E{epoch+1}{ext}"
            model.eval()
            save_checkpoint(model, args.family, args.layer, mpath,
                            {**vars(args), "epochs_at_save": epoch + 1}, {})
            model.train()
            print(f"[{ts()}] milestone checkpoint → {mpath}", flush=True)

    # ---- quick sanity eval (real comparison runs via the eval scripts) ----
    model.eval()
    z_probe = get_z_sparse(model.sae, X_probe, device=device)
    z_test  = get_z_sparse(model.sae, X_test,  device=device)
    auroc   = eval_probe_auroc(z_probe, Y_probe, z_test, Y_test)
    x_recon = get_reconstructions(model.sae, X_test, device=device)
    metrics = {
        "layer": args.layer, "cond_weight": args.cond_weight,
        "auroc_sparse_id": auroc,
        "r2": compute_r2(X_test, x_recon),
        "mse": compute_mse(X_test, x_recon),
        "l0": compute_l0(z_test),
    }

    if args.ckpt_path:
        save_checkpoint(model, args.family, args.layer, args.ckpt_path,
                        {**vars(args), **{k: cfg[k] for k in
                         ("train_samples", "epochs", "lr", "batch")}}, metrics)
        print(f"[{ts()}] Checkpoint → {args.ckpt_path}", flush=True)

    print(json.dumps(metrics), flush=True)
    print(f"[{ts()}] DONE: AUROC_id={auroc:.4f} R²={metrics['r2']:.4f} "
          f"L0={metrics['l0']:.1f}", flush=True)


if __name__ == "__main__":
    main()
