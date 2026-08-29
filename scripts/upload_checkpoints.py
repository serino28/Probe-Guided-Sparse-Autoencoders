"""
Upload ProbeSAE checkpoints to a private HuggingFace repository.

Usage
-----
    python scripts/upload_checkpoints.py \
        --repo  [anonymous]/probesae-checkpoints \
        --token hf_...

The script will:
  1. Create the repository (private) if it does not exist.
  2. Upload scripts/hf_model_card.md as README.md.
  3. Walk models/ and upload every .pt file, preserving the sub-directory
     structure:
       models/toxicity/gemma/*.pt  →  toxicity/gemma/*.pt
       models/toxicity/llama/*.pt  →  toxicity/llama/*.pt
       models/sentiment/gemma/*.pt →  sentiment/gemma/*.pt
       models/sentiment/llama/*.pt →  sentiment/llama/*.pt

Large files (> 5 GB total) are uploaded with the HuggingFace LFS backend
automatically via huggingface_hub — no manual git-lfs setup required.

Resume behaviour
----------------
Files already present in the repo at the expected path (checked via
repo_file_exists) are skipped unless --force is passed.

Requirements
------------
    pip install huggingface-hub>=0.22
"""

import argparse
import sys
from pathlib import Path

try:
    from huggingface_hub import (
        HfApi,
        create_repo,
        upload_file,
        repo_info,
    )
    from huggingface_hub.utils import RepositoryNotFoundError
except ImportError:
    sys.exit(
        "huggingface-hub is not installed.\n"
        "Run:  pip install huggingface-hub>=0.22"
    )

ROOT = Path(__file__).resolve().parent.parent  # repo root
MODELS_DIR = ROOT / "models"
MODEL_CARD = ROOT / "scripts" / "hf_model_card.md"

# Expected directory layout under models/
EXPECTED_SUBDIRS = [
    "toxicity/gemma",
    "toxicity/llama",
    "sentiment/gemma",
    "sentiment/llama",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Upload ProbeSAE checkpoints to HuggingFace.")
    p.add_argument(
        "--repo",
        required=True,
        help="HuggingFace repo id, e.g. [anonymous]/probesae-checkpoints",
    )
    p.add_argument(
        "--token",
        default=None,
        help="HuggingFace write token (or set HF_TOKEN env var).",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-upload files that already exist in the repository.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be uploaded without actually uploading.",
    )
    return p.parse_args()


def file_exists_in_repo(api: HfApi, repo_id: str, path_in_repo: str) -> bool:
    """Return True if path_in_repo is already present in the repo."""
    try:
        result = list(api.get_paths_info(
            repo_id=repo_id, paths=[path_in_repo], repo_type="model"
        ))
        return len(result) > 0
    except Exception:
        return False


def ensure_repo(api: HfApi, repo_id: str, dry_run: bool) -> None:
    """Create the repo (private) if it does not already exist."""
    try:
        api.repo_info(repo_id=repo_id, repo_type="model")
        print(f"  Repository already exists: {repo_id}")
    except RepositoryNotFoundError:
        if dry_run:
            print(f"  [dry-run] Would create private repo: {repo_id}")
        else:
            create_repo(
                repo_id=repo_id,
                repo_type="model",
                private=True,
                token=api.token,
            )
            print(f"  Created private repository: {repo_id}")


def upload(
    api: HfApi,
    local_path: Path,
    path_in_repo: str,
    repo_id: str,
    force: bool,
    dry_run: bool,
    commit_message: str = "upload checkpoint",
) -> None:
    """Upload a single file, skipping if already present (unless --force)."""
    if not force and not dry_run:
        if file_exists_in_repo(api, repo_id, path_in_repo):
            print(f"  SKIP  {path_in_repo}  (already uploaded; use --force to overwrite)")
            return

    size_mb = local_path.stat().st_size / 1_048_576
    tag = "[dry-run] " if dry_run else ""
    print(f"  {tag}UPLOAD  {path_in_repo}  ({size_mb:.0f} MB)")

    if not dry_run:
        upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="model",
            token=api.token,
            commit_message=commit_message,
        )


def main() -> None:
    args = parse_args()

    # ------------------------------------------------------------------
    # Preflight checks
    # ------------------------------------------------------------------
    if not MODELS_DIR.exists():
        sys.exit(
            f"models/ directory not found at {MODELS_DIR}.\n"
            "Download the fine-tuned checkpoints first (see README.md)."
        )

    if not MODEL_CARD.exists():
        sys.exit(f"Model card not found at {MODEL_CARD}.")

    api = HfApi(token=args.token)

    # ------------------------------------------------------------------
    # 1. Ensure the repo exists
    # ------------------------------------------------------------------
    print(f"\n[1/3] Repository: {args.repo}")
    ensure_repo(api, args.repo, args.dry_run)

    # ------------------------------------------------------------------
    # 2. Upload the model card as README.md
    # ------------------------------------------------------------------
    print("\n[2/3] Model card → README.md")
    upload(
        api=api,
        local_path=MODEL_CARD,
        path_in_repo="README.md",
        repo_id=args.repo,
        force=args.force,
        dry_run=args.dry_run,
        commit_message="add model card",
    )

    # ------------------------------------------------------------------
    # 3. Upload checkpoints
    # ------------------------------------------------------------------
    print("\n[3/3] Checkpoints")

    checkpoints = sorted(MODELS_DIR.rglob("*.pt"))
    if not checkpoints:
        print("  No .pt files found under models/ — nothing to upload.")
        return

    n_total = len(checkpoints)
    n_uploaded = 0
    n_skipped = 0

    for local_path in checkpoints:
        # Compute the relative path inside the repo
        # models/toxicity/gemma/gemma_L16_B1.0_N100000.pt
        #   → toxicity/gemma/gemma_L16_B1.0_N100000.pt
        rel = local_path.relative_to(MODELS_DIR)
        path_in_repo = rel.as_posix()

        size_mb = local_path.stat().st_size / 1_048_576
        if not args.force and not args.dry_run:
            if file_exists_in_repo(api, args.repo, path_in_repo):
                print(f"  SKIP  {path_in_repo}  ({size_mb:.0f} MB)")
                n_skipped += 1
                continue

        tag = "[dry-run] " if args.dry_run else ""
        print(f"  {tag}UPLOAD  {path_in_repo}  ({size_mb:.0f} MB)")
        if not args.dry_run:
            upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=path_in_repo,
                repo_id=args.repo,
                repo_type="model",
                token=api.token,
                commit_message=f"add {path_in_repo}",
            )
        n_uploaded += 1

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\nDone. {n_uploaded} uploaded, {n_skipped} skipped, {n_total} total.")
    if not args.dry_run:
        print(f"Repository: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
