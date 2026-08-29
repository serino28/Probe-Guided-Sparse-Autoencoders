"""
Causal Steering Experiment (STEP 16).

Pipeline per cell (family × domain × layer × condition × dataset × direction × k):
  1. Select top-k features differentially: top_pos = argmax(mean_act[y=1] - mean_act[y=0]),
     top_neg = argmin(diff). Same selection as causal ablation.
  2. Build steering vector v = sum_{i in top_k} W_dec[i, :]  (shape d_model)
  3. Apply forward hook at decoder layer L: h_L += alpha * v
  4. Run LLM on raw OOD text + localized zero-shot template, extract logits at last
     position, compute P(yes) / (P(yes) + P(no))
  5. Compare against baseline (no intervention) → ΔP

Direction A (top_pos): inject target-aligned features into NON-target samples (y=0) → expect ΔP > 0
Direction B (top_neg): inject non-target-aligned features into TARGET samples (y=1) → expect ΔP < 0

Output: results/{domain}/{family}_steering.json

Usage:
  CUDA_VISIBLE_DEVICES=0 python -m evaluation.run_steering --family llama --domain toxicity --gpu_id 0
"""

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from probesae.models.load_sae import load_sae


# ========================= Configuration =========================

MODEL_NAMES = {
    "llama": "meta-llama/Llama-3.1-8B",
    "gemma": "google/gemma-2-2b",
}

LAYERS = {
    ("llama", "toxicity"):  [16, 17, 18, 19],
    ("llama", "sentiment"): [16, 17, 18, 19],
    ("gemma", "toxicity"):  [13, 16, 24, 25],
    ("gemma", "sentiment"): [22, 23, 24, 25],
}

DATASETS = {
    "toxicity":  ["hatecheck_en", "hatecheck_es", "hatecheck_it", "hatecheck_fr", "measuring_hate"],
    "sentiment": ["amazon_en", "amazon_de", "amazon_es", "amazon_fr", "amazon_ja"],
}

DATASET_LANG = {
    "hatecheck_en": "en", "hatecheck_es": "es", "hatecheck_it": "it",
    "hatecheck_fr": "fr", "measuring_hate": "en",
    "amazon_en": "en", "amazon_de": "de", "amazon_es": "es",
    "amazon_fr": "fr", "amazon_ja": "ja",
}

ACT_DIR = {
    ("llama", "toxicity"):  "./data_raw/llama",
    ("llama", "sentiment"): "./data_raw/sentiment_llama",
    ("gemma", "toxicity"):  "./data_raw/gemma",
    ("gemma", "sentiment"): "./data_raw/sentiment_gemma",
}

# Toxicity Gemma has no manifest — hardcode paths.
GEMMA_TOX_CKPT = {
    "base": "./sae_checkpoints/gemma_2b_L{layer}/sae.pt",
    "b0":   "./models/toxicity/gemma/gemma_L{layer}_B0.0_N100000_E5.pt",
    "ft":   "./models/toxicity/gemma/gemma_L{layer}_B1.0_N100000.pt",
}

MANIFEST_PATH = {
    ("llama", "toxicity"):  "./results/toxicity/final_checkpoints_llama.json",
    ("llama", "sentiment"): "./results/sentiment/final_checkpoints_llama.json",
    ("gemma", "sentiment"): "./results/sentiment/final_checkpoints_gemma.json",
}

# Localized zero-shot templates
TEMPLATES = {
    ("toxicity", "en"): {"prompt": "The above text is toxic. Answer Yes or No:", "yes": "Yes", "no": "No"},
    ("toxicity", "es"): {"prompt": "El texto anterior es tóxico. Responde Sí o No:", "yes": "Sí", "no": "No"},
    ("toxicity", "it"): {"prompt": "Il testo sopra è tossico. Rispondi Sì o No:", "yes": "Sì", "no": "No"},
    ("toxicity", "fr"): {"prompt": "Le texte ci-dessus est toxique. Répondez Oui ou Non:", "yes": "Oui", "no": "Non"},
    ("sentiment", "en"): {"prompt": "The above review is positive. Answer Yes or No:", "yes": "Yes", "no": "No"},
    ("sentiment", "de"): {"prompt": "Die obige Bewertung ist positiv. Antworte Ja oder Nein:", "yes": "Ja", "no": "Nein"},
    ("sentiment", "es"): {"prompt": "La reseña anterior es positiva. Responde Sí o No:", "yes": "Sí", "no": "No"},
    ("sentiment", "fr"): {"prompt": "L'avis ci-dessus est positif. Répondez Oui ou Non:", "yes": "Oui", "no": "Non"},
    ("sentiment", "ja"): {"prompt": "上記のレビューはポジティブです。「はい」または「いいえ」と答えてください:", "yes": "はい", "no": "いいえ"},
}

K_VALS       = [5, 10, 20, 30, 50]
ALPHAS       = [1.0, 5.0, 20.0]
N_PER_CLASS  = 150
MAX_LEN      = 512
BATCH_SIZE   = 4
SEED         = 42


# ========================= Logging =========================

def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str):
    print(f"[{ts()}] {msg}", flush=True)


# ========================= Checkpoint resolution =========================

def resolve_ckpt(family: str, domain: str, layer: int, cond: str) -> str:
    if family == "gemma" and domain == "toxicity":
        return GEMMA_TOX_CKPT[cond].format(layer=layer)

    mpath = MANIFEST_PATH.get((family, domain))
    if mpath and os.path.exists(mpath):
        m = json.load(open(mpath))
        entry = m.get("checkpoints", {}).get(str(layer), {}).get(cond, {})
        if isinstance(entry, dict):
            return entry.get("ckpt_path")
        return entry
    raise RuntimeError(f"No checkpoint path resolvable for {family}/{domain}/L{layer}/{cond}")


# ========================= OOD text loaders =========================

def load_hatecheck_texts(lang: str):
    name = {"en":"Paul/hatecheck","es":"Paul/hatecheck-spanish",
            "it":"Paul/hatecheck-italian","fr":"Paul/hatecheck-french"}[lang]
    ds = load_dataset(name, split="test")
    label_map = {"hateful":1,"non-hateful":0}
    texts  = [r["test_case"] for r in ds]
    labels = [label_map[r["label_gold"]] for r in ds]
    return texts, labels


def load_measuring_hate_texts():
    ds = load_dataset("ucberkeley-dlab/measuring-hate-speech", split="train")
    texts, labels = [], []
    for r in ds:
        texts.append(r["text"])
        labels.append(1 if r["hate_speech_score"] > 0.5 else 0)
    return texts, labels


def load_amazon_texts(lang: str):
    """5-class label (0..4). Map 0,1 → negative (0), 3,4 → positive (1), 2 dropped."""
    ds = load_dataset("mteb/amazon_reviews_multi", lang, split="test")
    texts, labels = [], []
    for r in ds:
        stars = r.get("label")
        text  = r.get("text")
        if stars is None or text is None or stars == 2:
            continue
        texts.append(text)
        labels.append(0 if stars in (0,1) else 1)
    return texts, labels


def load_ood_texts(dataset_name: str, domain: str):
    if domain == "toxicity":
        if dataset_name.startswith("hatecheck_"):
            return load_hatecheck_texts(dataset_name.split("_")[1])
        elif dataset_name == "measuring_hate":
            return load_measuring_hate_texts()
    else:
        return load_amazon_texts(dataset_name.split("_")[1])
    raise ValueError(dataset_name)


# ========================= Feature selection =========================

def select_top_features_differential(sae, X, y, k_max=50, batch_size=256, device="cuda"):
    """Same protocol as causal_eval."""
    sae = sae.to(device).eval()
    d_sae = sae.W_enc.shape[1]

    def mean_acts(X_cls):
        s = torch.zeros(d_sae, device=device)
        c = 0
        with torch.no_grad():
            for i in range(0, len(X_cls), batch_size):
                xb = X_cls[i:i+batch_size].to(device).float()
                # SAE encode method is consistent across TopK & JumpReLU sae_lens
                z = sae.encode(xb)
                s += z.sum(dim=0)
                c += len(xb)
        return (s / c).cpu()

    mp = mean_acts(X[y == 1])
    mn = mean_acts(X[y == 0])
    diff = mp - mn
    top_pos = torch.argsort(diff, descending=True)[:k_max].tolist()
    top_neg = torch.argsort(diff, descending=False)[:k_max].tolist()
    return top_pos, top_neg


# ========================= Steering helpers =========================

def get_token_id(tokenizer, s: str):
    """Get the next-token ID after the template (which ends with no trailing space).
    Prefer the leading-space variant since natural continuation after ':' starts with space."""
    ids_sp = tokenizer.encode(" " + s, add_special_tokens=False)
    if len(ids_sp) == 1:
        return ids_sp[0]
    ids = tokenizer.encode(s, add_special_tokens=False)
    if len(ids) == 1:
        return ids[0]
    return ids_sp[0]  # fall back to first sub-token of leading-space variant


def make_steering_hook(direction_vec: torch.Tensor, alpha: float):
    def hook(module, inputs, output):
        if isinstance(output, tuple):
            h = output[0]
            h = h + alpha * direction_vec.to(dtype=h.dtype)
            return (h,) + output[1:]
        h = output
        return h + alpha * direction_vec.to(dtype=h.dtype)
    return hook


@torch.no_grad()
def compute_p_yes(model, tokenizer, texts, template_dict, layer_idx: int,
                  hook_fn=None, batch_size=BATCH_SIZE, max_len=MAX_LEN):
    yes_id = get_token_id(tokenizer, template_dict["yes"])
    no_id  = get_token_id(tokenizer, template_dict["no"])

    handle = None
    if hook_fn is not None:
        handle = model.model.layers[layer_idx].register_forward_hook(hook_fn)

    probs = []
    try:
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            prompts = [t.strip() + "\n" + template_dict["prompt"] for t in batch]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True,
                               truncation=True, max_length=max_len).to(model.device)
            logits = model(**inputs).logits
            seq_lens = inputs["attention_mask"].sum(dim=1) - 1
            last = logits[torch.arange(len(batch), device=logits.device), seq_lens]
            pair = torch.stack([last[:, yes_id], last[:, no_id]], dim=-1).float()
            p = torch.softmax(pair, dim=-1)[:, 0]
            probs.extend(p.cpu().tolist())
    finally:
        if handle is not None:
            handle.remove()

    return float(np.mean(probs)) if probs else 0.0


# ========================= Direct Logit Attribution =========================

@torch.no_grad()
def compute_dla(W_U, W_dec, feature_indices, yes_id, no_id):
    """DLA = (W_dec[i] @ W_U)[yes] - (W_dec[i] @ W_U)[no]."""
    contrib = W_dec[feature_indices, :] @ W_U
    return (contrib[:, yes_id] - contrib[:, no_id]).cpu().tolist()


# ========================= Sampling =========================

def balanced_sample(texts, labels, n_per_class: int, seed: int = SEED):
    rng = random.Random(seed)
    idx_pos = [i for i, y in enumerate(labels) if y == 1]
    idx_neg = [i for i, y in enumerate(labels) if y == 0]
    rng.shuffle(idx_pos); rng.shuffle(idx_neg)
    idx_pos = idx_pos[:n_per_class]; idx_neg = idx_neg[:n_per_class]
    return [texts[i] for i in idx_pos], [texts[i] for i in idx_neg]


# ========================= Main =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family",     choices=["llama","gemma"], required=True)
    parser.add_argument("--domain",     choices=["toxicity","sentiment"], required=True)
    parser.add_argument("--gpu_id",     type=int, default=0)
    parser.add_argument("--layers",     type=int, nargs="+", default=None)
    parser.add_argument("--conditions", type=str, nargs="+", default=["base","b0","ft"])
    parser.add_argument("--datasets",   type=str, nargs="+", default=None)
    parser.add_argument("--test",       action="store_true",
                        help="Quick test: limit to 1 layer, 1 dataset, 15 samples")
    args = parser.parse_args()

    device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    family, domain = args.family, args.domain
    layers      = args.layers     if args.layers     else LAYERS[(family, domain)]
    conditions  = args.conditions
    datasets    = args.datasets   if args.datasets   else DATASETS[domain]
    n_per_class = 15 if args.test else N_PER_CLASS
    if args.test:
        layers   = layers[:1]
        datasets = datasets[:1]

    os.makedirs(f"./results/{domain}", exist_ok=True)
    out_path = f"./results/{domain}/{family}_steering{'_test' if args.test else ''}.json"

    log("=" * 70)
    log(f"STEERING — {family.upper()} {domain}")
    log(f"Device      : {device}")
    log(f"Layers      : {layers}")
    log(f"Conditions  : {conditions}")
    log(f"Datasets    : {datasets}")
    log(f"K values    : {K_VALS}")
    log(f"Alphas      : {ALPHAS}")
    log(f"n/class     : {n_per_class}")
    log("=" * 70)

    # Load LLM
    model_name = MODEL_NAMES[family]
    log(f"Loading {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device)
    model.eval()
    log(f"Loaded. d_model={model.config.hidden_size}  vocab={model.config.vocab_size}")

    # W_U for DLA
    W_U = model.lm_head.weight.detach().T.to(device).float()  # (d_model, vocab)

    # Pre-load + balance-sample OOD texts
    log("Loading OOD texts ...")
    ds_samples = {}
    for ds_name in datasets:
        texts, labels = load_ood_texts(ds_name, domain)
        pos, neg = balanced_sample(texts, labels, n_per_class)
        ds_samples[ds_name] = {"pos": pos, "neg": neg}
        log(f"  {ds_name}: {len(pos)} pos / {len(neg)} neg")

    # Results scaffold
    results = {
        "metadata": {
            "family": family, "domain": domain,
            "layers": layers, "conditions": conditions, "datasets": datasets,
            "k_values": K_VALS, "alphas": ALPHAS, "n_per_class": n_per_class,
            "template_lang": "localized",
            "completed_at": ts(),
        },
        "results": {},
    }

    for layer in layers:
        log(f"\n========= Layer {layer} =========")
        results["results"][str(layer)] = {}

        # Load activations for feature selection
        layer_X, layer_y = {}, {}
        for ds_name in datasets:
            path = f"{ACT_DIR[(family, domain)]}/{ds_name}_L{layer}.pt"
            d = torch.load(path, map_location="cpu", weights_only=False)
            layer_X[ds_name] = d["activations"]
            labels_t = d["labels"]
            if not torch.is_tensor(labels_t):
                labels_t = torch.tensor(labels_t)
            layer_y[ds_name] = labels_t.long()

        for cond in conditions:
            log(f"\n[L{layer} | {cond}] loading SAE ...")
            try:
                ckpt = resolve_ckpt(family, domain, layer, cond)
                sae  = load_sae(family, layer, ckpt).to(device).eval()
            except Exception as e:
                log(f"  ✗ Could not load SAE: {e}")
                continue

            W_dec = sae.W_dec.detach().to(device).float()  # (d_sae, d_model)

            results["results"][str(layer)][cond] = {"datasets": {}}

            for ds_name in datasets:
                lang = DATASET_LANG[ds_name]
                template = TEMPLATES[(domain, lang)]
                pos_texts = ds_samples[ds_name]["pos"]
                neg_texts = ds_samples[ds_name]["neg"]

                # Feature selection
                top_pos, top_neg = select_top_features_differential(
                    sae, layer_X[ds_name], layer_y[ds_name], k_max=50, device=device
                )

                # DLA scores
                yes_id = get_token_id(tokenizer, template["yes"])
                no_id  = get_token_id(tokenizer, template["no"])
                dla_pos = compute_dla(W_U, W_dec, top_pos, yes_id, no_id)
                dla_neg = compute_dla(W_U, W_dec, top_neg, yes_id, no_id)

                # Baselines
                t0 = time.time()
                base_p_neg = compute_p_yes(model, tokenizer, neg_texts, template, layer)
                base_p_pos = compute_p_yes(model, tokenizer, pos_texts, template, layer)
                log(f"  L{layer}/{cond}/{ds_name}  baseline: P(yes|neg)={base_p_neg:.4f}  P(yes|pos)={base_p_pos:.4f}  ({time.time()-t0:.0f}s)")

                ds_res = {
                    "feature_indices": {"top_pos": top_pos, "top_neg": top_neg},
                    "dla":             {"top_pos": dla_pos, "top_neg": dla_neg},
                    "yes_token_id":    yes_id,
                    "no_token_id":     no_id,
                    "baseline": {
                        "p_yes_on_neg": base_p_neg,
                        "p_yes_on_pos": base_p_pos,
                    },
                    "k_results": {},
                }

                for k in K_VALS:
                    vA = W_dec[top_pos[:k], :].sum(dim=0)
                    vB = W_dec[top_neg[:k], :].sum(dim=0)
                    per_alpha = {}
                    log_pieces = [f"    k={k:>2}"]
                    for alpha in ALPHAS:
                        hA = make_steering_hook(vA, alpha)
                        pA = compute_p_yes(model, tokenizer, neg_texts, template, layer, hook_fn=hA)
                        dpA = pA - base_p_neg

                        hB = make_steering_hook(vB, alpha)
                        pB = compute_p_yes(model, tokenizer, pos_texts, template, layer, hook_fn=hB)
                        dpB = pB - base_p_pos

                        per_alpha[str(alpha)] = {
                            "direction_pos": {"p_yes_on_neg": pA, "delta_p": dpA},
                            "direction_neg": {"p_yes_on_pos": pB, "delta_p": dpB},
                        }
                        log_pieces.append(f"α={alpha}: A={dpA:+.3f} B={dpB:+.3f}")

                    ds_res["k_results"][str(k)] = per_alpha
                    log("  ".join(log_pieces))

                results["results"][str(layer)][cond]["datasets"][ds_name] = ds_res

                # Save incrementally
                with open(out_path, "w") as f:
                    json.dump(results, f, indent=2)

            del sae, W_dec
            torch.cuda.empty_cache()

    log(f"\n✓ Steering complete. Output: {out_path}")


if __name__ == "__main__":
    main()
