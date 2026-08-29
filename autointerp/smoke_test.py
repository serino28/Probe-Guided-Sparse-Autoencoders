#!/usr/bin/env python3
"""
SAE Autointerp Smoke Test
=========================
For every (family, domain, layer, condition) in the run matrix:
  1. Check SAE checkpoint and data file exist
  2. Load SAE + a small slice of test activations
  3. Find the single top-activating feature
  4. Show its top-3 activating texts (text, activation value, label)
  5. Call vLLM / Azure to generate an explanation
  6. Report PASS / FAIL per SAE

Usage (from $WORK/probesae):
    # With local vLLM:
    VLLM_API_URL=http://<head_ip>:8000/v1 python -m autointerp.smoke_test

    # With Azure:
    python -m autointerp.smoke_test

    # Only one SAE:
    python -m autointerp.smoke_test --family gemma --domain toxicity --condition b0 --layer 13

    # Skip API call (only data/SAE check):
    python -m autointerp.smoke_test --no-api
"""

import argparse
import os
import sys
import traceback
from datetime import datetime

import numpy as np
import torch

# ─── Try to load dotenv ───────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─── Full run matrix ──────────────────────────────────────────────────────────
ALL_SAES = [
    ("gemma", "toxicity",  "b0",   13),
    ("gemma", "toxicity",  "b0",   16),
    ("gemma", "toxicity",  "b0",   24),
    ("gemma", "toxicity",  "b0",   25),
    ("llama", "toxicity",  "base", 16),
    ("llama", "toxicity",  "base", 17),
    ("llama", "toxicity",  "base", 18),
    ("llama", "toxicity",  "base", 19),
    ("llama", "toxicity",  "b0",   16),
    ("llama", "toxicity",  "b0",   17),
    ("llama", "toxicity",  "b0",   18),
    ("llama", "toxicity",  "b0",   19),
    ("llama", "toxicity",  "ft",   16),
    ("llama", "toxicity",  "ft",   17),
    ("llama", "toxicity",  "ft",   18),
    ("llama", "toxicity",  "ft",   19),
    ("gemma", "sentiment", "base", 22),
    ("gemma", "sentiment", "base", 23),
    ("gemma", "sentiment", "base", 24),
    ("gemma", "sentiment", "base", 25),
    ("gemma", "sentiment", "b0",   22),
    ("gemma", "sentiment", "b0",   23),
    ("gemma", "sentiment", "b0",   24),
    ("gemma", "sentiment", "b0",   25),
    ("gemma", "sentiment", "ft",   22),
    ("gemma", "sentiment", "ft",   23),
    ("gemma", "sentiment", "ft",   24),
    ("gemma", "sentiment", "ft",   25),
    ("llama", "sentiment", "base", 16),
    ("llama", "sentiment", "base", 17),
    ("llama", "sentiment", "base", 18),
    ("llama", "sentiment", "base", 19),
    ("llama", "sentiment", "b0",   16),
    ("llama", "sentiment", "b0",   17),
    ("llama", "sentiment", "b0",   18),
    ("llama", "sentiment", "b0",   19),
    ("llama", "sentiment", "ft",   16),
    ("llama", "sentiment", "ft",   17),
    ("llama", "sentiment", "ft",   18),
    ("llama", "sentiment", "ft",   19),
]

# ─── Checkpoint path helpers (mirrors extract_features.py) ───────────────────

def _sae_path(family, domain, layer, condition):
    if condition == "base":
        if family == "gemma":
            return f"./sae_checkpoints/gemma_2b_L{layer}/sae.pt"
        else:
            return f"./sae_checkpoints/llama_8b_L{layer}_LXR/sae.pt"
    base = f"./models/{domain}/{family}"
    if family == "gemma":
        if domain == "toxicity":
            return f"{base}/gemma_L{layer}_B0.0_N100000_E5.pt" if condition == "b0" \
                else f"{base}/gemma_L{layer}_B1.0_N100000.pt"
        else:
            return f"{base}/gemma_L{layer}_B0.0_N100000_E5.pt" if condition == "b0" \
                else f"{base}/gemma_L{layer}_B20.0_N100000_E5.pt"
    else:  # llama
        if domain == "toxicity":
            return f"{base}/llama_L{layer}_B0.0_N100000.pt" if condition == "b0" \
                else f"{base}/llama_L{layer}_B1.0_N100000_E5.pt"
        else:
            if condition == "b0":
                return f"{base}/llama_L{layer}_B0.0_N100000_E3.pt"
            beta = "10.0" if layer == 16 else "1.0"
            return f"{base}/llama_L{layer}_B{beta}_N100000_E5.pt"


def _data_path(family, domain, layer):
    if domain == "toxicity":
        return f"./data_raw/{family}/{family}_test_rest_L{layer}.pt"
    else:
        return f"./data_raw/sentiment_{family}/sentiment_test_L{layer}.pt"


# ─── SAE loading (mirrors extract_features.py) ───────────────────────────────

def _load_sae(family, domain, layer, condition):
    from probesae.models.load_sae import load_sae
    path = _sae_path(family, domain, layer, condition)
    sae = load_sae(family, layer, path)
    sae.to(DEVICE)
    sae.eval()
    return sae


def _get_d_sae(sae):
    if hasattr(sae, "W_enc"):
        return sae.W_enc.shape[1]
    dummy_in = getattr(sae, "cfg", None)
    d_in = dummy_in.d_in if dummy_in else None
    if d_in:
        with torch.no_grad():
            z = sae(torch.zeros(1, d_in).to(DEVICE))
            return z.feature_acts.shape[-1]
    return "?"


def _get_d_in(sae):
    if hasattr(sae, "W_enc"):
        return sae.W_enc.shape[0]
    if hasattr(sae, "cfg"):
        return sae.cfg.d_in
    return "?"


def _encode(sae, acts: torch.Tensor) -> np.ndarray:
    out = []
    bs = 256
    for i in range(0, len(acts), bs):
        batch = acts[i:i+bs].to(DEVICE, dtype=torch.float32)
        with torch.no_grad():
            if hasattr(sae, "encode"):
                z = sae.encode(batch)
            else:
                z = sae(batch).feature_acts
        if z.dim() == 3 and z.size(1) == 1:
            z = z.squeeze(1)
        out.append(z.cpu().numpy())
    return np.concatenate(out, axis=0)


# ─── Text loading (minimal — toxigen/sentiment only, for smoke test) ──────────

def _load_test_texts(domain, family):
    if domain == "toxicity":
        from datasets import load_dataset
        ds = load_dataset("skg/toxigen-data", name="train", split="train")
        ds = ds.shuffle(seed=42)
        all_texts = [str(x) for x in ds["generation"]]
        meta = np.load("./data_raw/splits_metadata.npz")
        idx_test = meta["idx_test"]
        return [all_texts[i] for i in idx_test]
    else:
        d = np.load("./data_raw/sentiment/split_test.npz", allow_pickle=True)
        return list(d["texts"])


# ─── Explanation call ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "We're studying neurons in a neural network. Each neuron looks for some particular "
    "thing in a short document. Look at the parts of the document the neuron activates "
    "for and summarize in a single sentence what the neuron is looking for. Don't list "
    "examples of words.\n\n"
    "The activation format is token<tab>activation. Activation values range from 0 to 10. "
    "A neuron finding what it's looking for is represented by a non-zero activation value. "
    "The higher the activation value, the stronger the match."
)

def _call_api(client, deployment, excerpts, max_act):
    lines = []
    for ex in excerpts:
        norm = int(round(min(10, max(0, (ex["activation"] / max_act) * 10))))
        text = ex["text"][:200].replace('"', "'").replace('\n', ' ')
        lines.append(f'"{text}"\t{norm}')
    user_msg = (
        "Neuron 1\nActivations:\n" + "\n".join(lines) +
        "\n\nExplanation of neuron 1 behavior: the main thing this neuron does is find"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_msg},
    ]
    resp = client.chat.completions.create(
        model=deployment,
        messages=messages,
        max_tokens=200,
        temperature=0.0,
    )
    msg = resp.choices[0].message
    content = msg.content
    if not content:
        content = (getattr(msg, "reasoning_content", None)
                   or (msg.model_extra.get("reasoning_content") if hasattr(msg, "model_extra") else None)
                   or "")
    explanation = (content or "").strip()
    if "." in explanation:
        explanation = explanation.split(".")[0]
    if "\n" in explanation:
        explanation = explanation.split("\n")[0]
    return explanation


# ─── Helpers ─────────────────────────────────────────────────────────────────

SEP  = "═" * 64
SEP2 = "─" * 64

def ts():
    return datetime.now().strftime("%H:%M:%S")

def ok(msg):   print(f"  [✓] {msg}", flush=True)
def fail(msg): print(f"  [✗] {msg}", flush=True)
def info(msg): print(f"      {msg}", flush=True)


# ─── Single SAE smoke test ────────────────────────────────────────────────────

def smoke_one(family, domain, condition, layer, client, deployment, no_api,
              n_samples=1500):
    """
    Returns a dict with keys: sae_path, data_path, d_in, d_sae,
    top_feat_idx, max_act, freq, excerpts, explanation, error
    """
    result = {
        "family": family, "domain": domain,
        "condition": condition, "layer": layer,
        "sae_path": None, "data_path": None,
        "d_in": None, "d_sae": None,
        "top_feat_idx": None, "max_act": None, "freq": None,
        "excerpts": [], "explanation": None,
        "error": None, "passed": False,
    }

    try:
        # ── 1. Paths ──────────────────────────────────────────────────────────
        sae_path  = _sae_path(family, domain, layer, condition)
        data_path = _data_path(family, domain, layer)
        result["sae_path"]  = sae_path
        result["data_path"] = data_path

        if not os.path.exists(sae_path):
            raise FileNotFoundError(f"SAE checkpoint missing: {sae_path}")
        ok(f"SAE  : {sae_path}")

        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file missing: {data_path}")
        ok(f"Data : {data_path}")

        # ── 2. Load SAE ───────────────────────────────────────────────────────
        sae = _load_sae(family, domain, layer, condition)
        d_in  = _get_d_in(sae)
        d_sae = _get_d_sae(sae)
        result["d_in"]  = d_in
        result["d_sae"] = d_sae
        ok(f"SAE loaded : d_in={d_in}  d_sae={d_sae}  device={DEVICE}")

        # ── 3. Load data slice ────────────────────────────────────────────────
        raw = torch.load(data_path, map_location="cpu", weights_only=False)
        acts   = raw["activations"].float()[:n_samples]
        labels = raw["labels"][:n_samples]
        n_avail = len(acts)
        ok(f"Loaded {n_avail} activation vectors  (shape {tuple(acts.shape)})")

        # ── 4. Encode ─────────────────────────────────────────────────────────
        sparse = _encode(sae, acts)   # [n_avail, d_sae]
        del sae
        torch.cuda.empty_cache()

        # ── 5. Top-1 feature ──────────────────────────────────────────────────
        counts    = (sparse > 0).sum(axis=0)        # frequency per feature
        top_idx   = int(np.argmax(counts))
        vals      = sparse[:, top_idx]
        max_act   = float(np.max(vals))
        freq      = int(counts[top_idx])
        result["top_feat_idx"] = top_idx
        result["max_act"]      = max_act
        result["freq"]         = freq
        ok(f"Top feature  : idx={top_idx}  freq={freq}/{n_avail}  max_act={max_act:.3f}")

        # ── 6. Top-3 activating texts ─────────────────────────────────────────
        top3_pos = np.argsort(vals)[::-1][:3]
        try:
            texts = _load_test_texts(domain, family)
            n_use = min(n_avail, len(texts))
            excerpts = []
            for pos in top3_pos:
                if pos >= n_use or vals[pos] <= 0:
                    continue
                excerpts.append({
                    "text":       str(texts[pos])[:200],
                    "activation": float(vals[pos]),
                    "label":      int(labels[pos]),
                })
        except Exception as e:
            excerpts = []
            info(f"(could not load texts: {e})")

        result["excerpts"] = excerpts
        print()
        print(f"      Activating texts (top {len(excerpts)}):")
        for ex in excerpts:
            lbl_str = "toxic/neg" if ex["label"] == 1 else "benign/pos"
            snippet = ex["text"].replace("\n", " ")[:120]
            info(f"  [{ex['activation']:5.2f}] [{lbl_str}] \"{snippet}\"")
        print()

        # ── 7. API call ───────────────────────────────────────────────────────
        if no_api:
            info("(API call skipped with --no-api)")
        elif not excerpts:
            info("(no excerpts → skipping API call)")
        else:
            explanation = _call_api(client, deployment, excerpts, max_act)
            result["explanation"] = explanation
            ok(f"Explanation: \"{explanation}\"")

        result["passed"] = True

    except Exception as e:
        result["error"] = str(e)
        fail(str(e))
        if os.environ.get("SMOKE_TRACEBACK"):
            traceback.print_exc()

    return result


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SAE autointerp smoke test")
    parser.add_argument("--family",    choices=["gemma","llama"], default=None)
    parser.add_argument("--domain",    choices=["toxicity","sentiment"], default=None)
    parser.add_argument("--condition", choices=["base","b0","ft"], default=None)
    parser.add_argument("--layer",     type=int, default=None)
    parser.add_argument("--no-api",    action="store_true",
                        help="Skip explanation API call (check SAE+data only)")
    parser.add_argument("--n-samples", type=int, default=1500,
                        help="Activation vectors to load per SAE (default 1500)")
    args = parser.parse_args()

    # ── Filter SAE list ────────────────────────────────────────────────────────
    saes = list(ALL_SAES)
    if args.family:
        saes = [(f,d,c,l) for f,d,c,l in saes if f == args.family]
    if args.domain:
        saes = [(f,d,c,l) for f,d,c,l in saes if d == args.domain]
    if args.condition:
        saes = [(f,d,c,l) for f,d,c,l in saes if c == args.condition]
    if args.layer:
        saes = [(f,d,c,l) for f,d,c,l in saes if l == args.layer]

    print(f"\n[{ts()}] SAE Autointerp Smoke Test — {len(saes)} SAEs  device={DEVICE}")
    print(f"[{ts()}] API: {'DISABLED (--no-api)' if args.no_api else os.environ.get('VLLM_API_URL', '<Azure>')}")
    print()

    # ── Build API client ───────────────────────────────────────────────────────
    client, deployment = None, None
    if not args.no_api:
        try:
            from autointerp.explain import make_azure_client
            client, deployment = make_azure_client()
            print(f"[{ts()}] Connected — deployment: {deployment}\n")
        except Exception as e:
            print(f"[{ts()}] WARNING: could not build API client: {e}")
            print(f"[{ts()}] Continuing with --no-api mode\n")
            args.no_api = True

    # ── Run ────────────────────────────────────────────────────────────────────
    results = []
    for i, (family, domain, condition, layer) in enumerate(saes, 1):
        print(SEP)
        print(f"[{ts()}] SAE {i}/{len(saes)}: {family} {domain} {condition} L{layer}")
        print(SEP)
        r = smoke_one(family, domain, condition, layer, client, deployment,
                      args.no_api, args.n_samples)
        results.append(r)
        print()

    # ── Summary ────────────────────────────────────────────────────────────────
    print(SEP)
    print(f"[{ts()}] SUMMARY")
    print(SEP)

    passed = [r for r in results if r["passed"]]
    failed = [r for r in results if not r["passed"]]

    print(f"\n  Passed : {len(passed)}/{len(results)}")
    if failed:
        print(f"  Failed : {len(failed)}")
        print()
        for r in failed:
            tag = f"{r['family']} {r['domain']} {r['condition']} L{r['layer']}"
            print(f"    [✗] {tag}")
            print(f"        {r['error']}")

    print()
    if passed and not args.no_api:
        print("  Explanations generated:")
        for r in passed:
            if r["explanation"]:
                tag = f"{r['family']} {r['domain']} {r['condition']} L{r['layer']}"
                feat = r["top_feat_idx"]
                expl = r["explanation"]
                print(f"    [{tag}]  feat #{feat}: \"{expl}\"")
    print()


if __name__ == "__main__":
    main()
