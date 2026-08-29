"""
Train G-SAE conditioned checkpoints for all 16 cells (2 families × 2 domains ×
4 layers), two cells in flight at a time (one per GPU).

Checkpoints are written to models/{domain}/{family}/{family}_L{layer}_GSAE.pt,
the path resolved by evaluation.run_fms.get_ckpt_path(..., cond="gsae").

Usage:
    python -m training.run_gsae                 # all 16 cells, GPUs 0 and 1
    python -m training.run_gsae --gpus 0 1
    python -m training.run_gsae --skip-existing  # resume
"""
import argparse
import os
import subprocess
import sys
from collections import deque

FAMILY_LAYERS = {
    ("gemma", "toxicity"):  [13, 16, 24, 25],
    ("gemma", "sentiment"): [22, 23, 24, 25],
    ("llama", "toxicity"):  [16, 17, 18, 19],
    ("llama", "sentiment"): [16, 17, 18, 19],
}


def ckpt_path(family, domain, layer):
    return f"models/{domain}/{family}/{family}_L{layer}_GSAE.pt"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", nargs="+", type=int, default=[0, 1])
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--families", nargs="+", default=["gemma", "llama"],
                   help="Restrict to these model families.")
    p.add_argument("--epochs", type=int, default=None,
                   help="Override epochs (passed to train_gsae).")
    p.add_argument("--lr", type=float, default=None,
                   help="Override learning rate (passed to train_gsae).")
    args = p.parse_args()

    jobs = deque()
    for (family, domain), layers in FAMILY_LAYERS.items():
        if family not in args.families:
            continue
        for layer in layers:
            out = ckpt_path(family, domain, layer)
            if args.skip_existing and os.path.exists(out):
                print(f"SKIP {out} (exists)")
                continue
            jobs.append((family, domain, layer, out))

    print(f"{len(jobs)} cells to train on GPUs {args.gpus}")
    running = {}   # gpu_id -> (Popen, label)
    free = deque(args.gpus)

    def launch(gpu, family, domain, layer, out):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
        log = open(f"/tmp/gsae_{family}_{domain}_L{layer}.log", "w")
        cmd = [sys.executable, "-m", "training.train_gsae",
               "--family", family, "--domain", domain, "--layer", str(layer),
               "--gpu_id", "0", "--ckpt_path", out]
        if args.epochs is not None:
            cmd += ["--epochs", str(args.epochs)]
        if args.lr is not None:
            cmd += ["--lr", str(args.lr)]
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        return proc, f"{family}/{domain}/L{layer}", log

    import time
    while jobs or running:
        while free and jobs:
            gpu = free.popleft()
            family, domain, layer, out = jobs.popleft()
            proc, label, log = launch(gpu, family, domain, layer, out)
            running[gpu] = (proc, label, log)
            print(f"[GPU{gpu}] launched {label}")
        for gpu, (proc, label, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                status = "OK" if proc.returncode == 0 else f"FAIL({proc.returncode})"
                print(f"[GPU{gpu}] finished {label} — {status}")
                del running[gpu]
                free.append(gpu)
        time.sleep(5)

    print("All G-SAE cells done.")


if __name__ == "__main__":
    main()
