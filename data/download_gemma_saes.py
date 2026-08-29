"""
Download GemmaScope JumpReLU 16k SAE checkpoints for toxicity layers
(L13, L16, L24, L25) and save them locally as sae.pt files.

Release: gemma-scope-2b-pt-res-canonical
SAE IDs: layer_{L}/width_16k/canonical

Output: sae_checkpoints/gemma_2b_L{layer}/sae.pt

Skips layers where sae.pt already exists.

Usage:
    python -m data.download_gemma_saes [--layers 16 24 25]
"""
import argparse
import os
import sys
import torch
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

RELEASE  = "gemma-scope-2b-pt-res-canonical"
LAYERS   = [13, 16, 24, 25]
SAE_DIR  = "./sae_checkpoints"


def ts():
    return datetime.now().strftime("%H:%M:%S")


def download_layer(layer: int) -> str:
    save_dir  = os.path.join(SAE_DIR, f"gemma_2b_L{layer}")
    save_path = os.path.join(save_dir, "sae.pt")

    if os.path.exists(save_path):
        print(f"[{ts()}] L{layer}: already exists at {save_path} — skip", flush=True)
        return save_path

    sae_id = f"layer_{layer}/width_16k/canonical"
    print(f"[{ts()}] L{layer}: downloading {RELEASE} / {sae_id} ...", flush=True)

    from sae_lens import SAE
    sae, cfg_dict, _ = SAE.from_pretrained(release=RELEASE, sae_id=sae_id)
    sae.to(dtype=torch.float32)

    os.makedirs(save_dir, exist_ok=True)
    torch.save(
        {"cfg": sae.cfg, "state_dict": sae.state_dict(), "architecture": "jumprelu"},
        save_path,
    )
    print(f"[{ts()}] L{layer}: saved to {save_path}", flush=True)
    return save_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    args = parser.parse_args()

    print("=" * 60, flush=True)
    print("Gemma SAE Download — GemmaScope 2B 16k canonical", flush=True)
    print(f"Layers: {args.layers}", flush=True)
    print("=" * 60, flush=True)

    for layer in args.layers:
        try:
            download_layer(layer)
        except Exception as exc:
            print(f"[{ts()}] L{layer}: ERROR — {exc}", flush=True)
            raise

    print("\nAll downloads complete.", flush=True)


if __name__ == "__main__":
    main()
