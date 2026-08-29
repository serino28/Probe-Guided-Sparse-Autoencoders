"""
Prepare Sentiment140 splits + Amazon Reviews Multilingual OOD.

Mirrors the exact split logic from prepare_toxicity.py (ToxiGen):
  - shuffle(seed=42) on the full dataset
  - Probe:  first 4k pos + first 4k neg → shuffle (seed=42) → 8k balanced
  - Tuning: next 50k pos + 50k neg → shuffle (seed=42) → 100k balanced
  - Test:   sample ~166k from remaining (seed=42, matches ToxiGen test size)

Sentiment140 source: direct CSV download from Stanford
  (https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip)
  HuggingFace load_dataset("sentiment140") no longer works in datasets 4.x+
  because the dataset uses a legacy loading script.
  CSV columns (no header): polarity, id, date, query, user, text
  polarity: 0 = negative, 4 = positive → remapped to 0 / 1.

Amazon Reviews OOD (per language EN/DE/FR/ES/JA):
  - Load all available splits and concatenate via HuggingFace
  - Skip 3★; map 1-2★ → 0, 4-5★ → 1
  - Sample 5k pos + 5k neg (seed=42) → 10k balanced per language

Output:
    data_raw/sentiment/split_probe_8k.npz
    data_raw/sentiment/split_tuning_100k.npz
    data_raw/sentiment/split_test.npz
    data_raw/sentiment/ood/amazon_{lang}_10k.npz  (lang ∈ en,de,fr,es,ja)

Each .npz contains: texts (object array), labels (int32), indices (int64).

Usage:
    python -m data.prepare_sentiment
    python -m data.prepare_sentiment --skip_amazon
    python -m data.prepare_sentiment --force
"""
import argparse
import csv
import io
import json
import numpy as np
import os
import sys
import urllib.request
import zipfile
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

SEED          = 42
DATA_DIR      = "./data_raw/sentiment"
OOD_DIR       = os.path.join(DATA_DIR, "ood")
TEST_SIZE     = 166000       # match ToxiGen test set size
AMAZON_LANGS  = ["en", "de", "fr", "es", "ja"]
AMAZON_N      = 5000         # 5k per polarity = 10k per language

# Sentiment140 training CSV — direct Stanford download
S140_URL      = "https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip"
S140_CSV_NAME = "training.1600000.processed.noemoticon.csv"


def ts():
    return datetime.now().strftime("%H:%M:%S")


# ---------------------------------------------------------------------------
# Sentiment140
# ---------------------------------------------------------------------------

def _download_sentiment140_csv() -> tuple[list[str], list[int]]:
    """
    Download the Sentiment140 zip from Stanford, extract the training CSV in
    memory, return (texts, raw_labels) where raw_labels ∈ {0, 4}.
    CSV format (no header): polarity, id, date, query, user, text
    Encoding: latin-1 (tweets contain non-UTF8 characters).
    """
    print(f"[{ts()}] Downloading {S140_URL} ...", flush=True)
    with urllib.request.urlopen(S140_URL, timeout=120) as resp:
        zip_bytes = resp.read()
    print(f"[{ts()}] Downloaded {len(zip_bytes)/1e6:.1f} MB", flush=True)

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        with zf.open(S140_CSV_NAME) as f:
            raw = f.read().decode("latin-1")

    texts, raw_labels = [], []
    for row in csv.reader(io.StringIO(raw)):
        if len(row) < 6:
            continue
        texts.append(row[5])
        raw_labels.append(int(row[0]))

    print(f"[{ts()}] Parsed {len(texts)} rows from CSV", flush=True)
    return texts, raw_labels


def prepare_sentiment140():
    """
    Download Sentiment140, create probe/tuning/test splits, save as .npz.
    """
    texts, raw_labels = _download_sentiment140_csv()

    # Remap: 4 → 1 (positive), 0 → 0 (negative)
    labels = np.array([1 if l == 4 else 0 for l in raw_labels], dtype=np.int32)

    # Shuffle with seed=42, mirroring HuggingFace dataset.shuffle(seed=42)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(labels))
    texts  = [texts[i] for i in perm]
    labels = labels[perm]

    print(
        f"[{ts()}] Total: {len(texts)} | "
        f"pos={np.sum(labels==1)} neg={np.sum(labels==0)}",
        flush=True,
    )

    indices = np.arange(len(labels))
    pos_idx = indices[labels == 1]
    neg_idx = indices[labels == 0]

    # ---- Probe: 4k pos + 4k neg ----
    idx_probe = np.concatenate([pos_idx[:4000], neg_idx[:4000]])
    np.random.seed(SEED)
    np.random.shuffle(idx_probe)

    used_mask = np.zeros(len(labels), dtype=bool)
    used_mask[idx_probe] = True
    remaining = indices[~used_mask]

    # ---- Tuning: 50k pos + 50k neg ----
    rem_pos = remaining[labels[remaining] == 1]
    rem_neg = remaining[labels[remaining] == 0]
    limit   = min(50000, len(rem_pos), len(rem_neg))
    idx_tuning = np.concatenate([rem_pos[:limit], rem_neg[:limit]])
    np.random.seed(SEED)
    np.random.shuffle(idx_tuning)
    used_mask[idx_tuning] = True

    # ---- Test: sample ~166k from remaining (seed=42) ----
    idx_remaining = indices[~used_mask]
    if len(idx_remaining) > TEST_SIZE:
        np.random.seed(SEED)
        idx_test = np.random.choice(idx_remaining, size=TEST_SIZE, replace=False)
        np.random.seed(SEED)
        np.random.shuffle(idx_test)
    else:
        idx_test = idx_remaining

    print(
        f"[{ts()}] Splits: probe={len(idx_probe)} "
        f"tuning={len(idx_tuning)} test={len(idx_test)}",
        flush=True,
    )

    texts_arr = np.array(texts, dtype=object)
    os.makedirs(DATA_DIR, exist_ok=True)

    for split_name, idx in [
        ("probe_8k",    idx_probe),
        ("tuning_100k", idx_tuning),
        ("test",        idx_test),
    ]:
        path = os.path.join(DATA_DIR, f"split_{split_name}.npz")
        np.savez(
            path,
            texts=texts_arr[idx],
            labels=labels[idx].astype(np.int32),
            indices=idx.astype(np.int64),
        )
        print(
            f"[{ts()}]   {split_name}: {len(idx)} saved → {path}  "
            f"(pos={np.sum(labels[idx]==1)} neg={np.sum(labels[idx]==0)})",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Amazon Reviews OOD
# ---------------------------------------------------------------------------

def prepare_amazon_ood():
    """
    For each language, build a 10k balanced OOD set from mteb/amazon_reviews_multi.

    That repository stores JSONL files directly (no dataset script needed):
        {lang}/train.jsonl, {lang}/validation.jsonl, {lang}/test.jsonl
    Label mapping: 0=1★, 1=2★, 2=3★, 3=4★, 4=5★
    We map labels 0,1 → 0 (negative) and 3,4 → 1 (positive); skip 2 (3★).
    """
    from huggingface_hub import hf_hub_download
    os.makedirs(OOD_DIR, exist_ok=True)

    for lang in AMAZON_LANGS:
        out_path = os.path.join(OOD_DIR, f"amazon_{lang}_10k.npz")
        if os.path.exists(out_path):
            print(f"[{ts()}] Amazon {lang}: already exists — skip", flush=True)
            continue

        print(f"[{ts()}] Loading mteb/amazon_reviews_multi '{lang}' ...", flush=True)
        all_texts  = []
        all_labels = []

        for split_file in [f"{lang}/train.jsonl", f"{lang}/validation.jsonl",
                           f"{lang}/test.jsonl"]:
            try:
                local = hf_hub_download(
                    "mteb/amazon_reviews_multi", split_file, repo_type="dataset"
                )
                with open(local) as f:
                    for line in f:
                        d = json.loads(line)
                        lbl = int(d["label"])
                        text = str(d["text"])
                        if lbl in (0, 1):          # 1-2★ → negative
                            all_texts.append(text)
                            all_labels.append(0)
                        elif lbl in (3, 4):         # 4-5★ → positive
                            all_texts.append(text)
                            all_labels.append(1)
                        # lbl == 2 (3★) → skip
            except Exception as e:
                print(f"[{ts()}]   {split_file}: {e} — skip", flush=True)

        if not all_texts:
            print(f"[{ts()}] Amazon {lang}: no data loaded — skip", flush=True)
            continue

        all_labels_arr = np.array(all_labels, dtype=np.int32)
        pos_texts = [all_texts[i] for i in range(len(all_texts)) if all_labels[i] == 1]
        neg_texts = [all_texts[i] for i in range(len(all_texts)) if all_labels[i] == 0]

        print(
            f"[{ts()}] Amazon {lang}: {len(pos_texts)} pos | "
            f"{len(neg_texts)} neg (after filtering 3★)",
            flush=True,
        )

        # Sample AMAZON_N per polarity, seed=42
        rng = np.random.default_rng(SEED)
        n_pos = min(AMAZON_N, len(pos_texts))
        n_neg = min(AMAZON_N, len(neg_texts))

        pos_sel_idx = rng.choice(len(pos_texts), size=n_pos, replace=False)
        neg_sel_idx = rng.choice(len(neg_texts), size=n_neg, replace=False)

        sel_texts  = ([pos_texts[i] for i in pos_sel_idx] +
                      [neg_texts[i] for i in neg_sel_idx])
        sel_labels = np.array([1]*n_pos + [0]*n_neg, dtype=np.int32)

        # Shuffle combined (seed=42)
        rng2 = np.random.default_rng(SEED)
        perm = rng2.permutation(len(sel_labels))
        sel_texts  = [sel_texts[i] for i in perm]
        sel_labels = sel_labels[perm]

        np.savez(
            out_path,
            texts=np.array(sel_texts, dtype=object),
            labels=sel_labels,
            lang=np.bytes_(lang),
        )
        print(
            f"[{ts()}] Amazon {lang}: {len(sel_labels)} saved → {out_path}  "
            f"(pos={np.sum(sel_labels==1)} neg={np.sum(sel_labels==0)})",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_amazon", action="store_true",
                        help="Skip Amazon Reviews OOD download")
    parser.add_argument("--force", action="store_true",
                        help="Re-create even if output files already exist")
    args = parser.parse_args()

    print("=" * 60, flush=True)
    print("Sentiment Data Preparation  [STEP 8]", flush=True)
    print(f"Output base : {DATA_DIR}", flush=True)
    print(f"Test cap    : {TEST_SIZE:,}", flush=True)
    print("=" * 60, flush=True)

    # ---- Sentiment140 splits ----
    need_s140 = args.force or any(
        not os.path.exists(os.path.join(DATA_DIR, f"split_{n}.npz"))
        for n in ("probe_8k", "tuning_100k", "test")
    )

    if need_s140:
        print(f"\n>>> Sentiment140 splits", flush=True)
        prepare_sentiment140()
    else:
        print(f"\n>>> Sentiment140 splits: all present — skip", flush=True)

    # ---- Amazon Reviews OOD ----
    if not args.skip_amazon:
        print(f"\n>>> Amazon Reviews OOD ({AMAZON_LANGS})", flush=True)
        prepare_amazon_ood()
    else:
        print(f"\n>>> Amazon Reviews OOD: skipped (--skip_amazon)", flush=True)

    print(f"\n{'='*60}", flush=True)
    print("Step 8 complete.", flush=True)
    print(f"  Splits : {DATA_DIR}/split_{{probe_8k,tuning_100k,test}}.npz", flush=True)
    if not args.skip_amazon:
        print(f"  OOD    : {OOD_DIR}/amazon_{{en,de,fr,es,ja}}_10k.npz", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
