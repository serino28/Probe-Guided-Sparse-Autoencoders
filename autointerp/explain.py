#!/usr/bin/env python3
"""
Auto-Interpretability Explanation Generation via Azure OpenAI.

Credentials are loaded from .env (or environment variables):
  AZURE_OPENAI_ENDPOINT   — e.g. https://YOUR_RESOURCE.openai.azure.com/
  AZURE_OPENAI_API_KEY    — your Azure key
  AZURE_OPENAI_DEPLOYMENT — deployment name (default: gpt-oss-120b)
  AZURE_OPENAI_API_VERSION — API version (default: 2025-01-01-preview)

Usage:
    # Full run
    python -m autointerp.explain --input features.json --output explanations.json

    # Test mode (only 3 features)
    python -m autointerp.explain --input features.json --output explanations.json --test
"""
import json
import os
import argparse
from datetime import datetime
from tqdm import tqdm
import time

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv optional; fall back to env vars already set

try:
    from openai import AzureOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("Warning: openai package not available")


# ---------------------------------------------------------------------------
# Azure client factory — shared by explain, recall, and run_autointerp
# ---------------------------------------------------------------------------

def make_azure_client(deployment: str = None):
    """
    Build an OpenAI-compatible client from environment variables.

    Supports two backends, selected automatically:

    ── vLLM local (Leonardo HPC) ───────────────────────────────────────────
    Set VLLM_API_URL to use a self-hosted vLLM server (no content filter).
    Optionally set VLLM_MODEL to override the model name.
        VLLM_API_URL=http://<head_node_ip>:8000/v1
        VLLM_MODEL=gpt-oss-120b          # optional

    ── Azure OpenAI (default) ───────────────────────────────────────────────
        AZURE_OPENAI_ENDPOINT
        AZURE_OPENAI_API_KEY
        AZURE_OPENAI_API_VERSION         # default: 2025-01-01-preview
        AZURE_OPENAI_DEPLOYMENT          # default: gpt-oss-120b

    Returns (client, deployment_name) in both cases.
    """
    from openai import OpenAI

    vllm_url = os.environ.get("VLLM_API_URL", "").strip()

    if vllm_url:
        # ── vLLM backend ────────────────────────────────────────────────────
        if deployment is None:
            deployment = os.environ.get("VLLM_MODEL", "gpt-oss-120b")
        client = OpenAI(base_url=vllm_url, api_key="not-needed")
        return client, deployment

    # ── Azure backend ────────────────────────────────────────────────────────
    endpoint   = os.environ.get("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
    api_key    = os.environ.get("AZURE_OPENAI_API_KEY", "")
    api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")

    if not endpoint or not api_key:
        raise EnvironmentError(
            "Set either VLLM_API_URL (for local vLLM) or "
            "AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_API_KEY (for Azure)."
        )

    # Azure AI Foundry project URLs include /api/projects/<name> but the
    # OpenAI-compatible API lives at the base domain — strip the suffix.
    if "/api/projects/" in endpoint:
        endpoint = endpoint.split("/api/projects/")[0]

    if deployment is None:
        deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-oss-120b")

    client = AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
    )
    return client, deployment


# ---------------------------------------------------------------------------
# Prompts
#
# The explainer follows Bills et al. (2023), "Language models can explain
# neurons in language models" (the OpenAI neuron-explainer protocol).
#
# Layout, matching the original:
#
#     Neuron <id>
#     Activations:
#     <start>
#     <excerpt><tab><activation>
#     <end>
#     ...
#
#     Same activations, but with all zeros filtered out:
#     <start>
#     ...
#     <end>
#
#     Explanation of neuron <id> behavior: the main thing this neuron does is find
#
# together with the original's 0-10 normalisation against the feature maximum,
# its three-shot priming, its completion prefix, and temperature 0.
#
# ONE UNAVOIDABLE DIFFERENCE — the activation unit.
#   The original pairs each *token* of a document with its own activation. Our
#   classification setup reads the residual stream at the final token, so the
#   extractor (autointerp/extract_features.py) stores a single activation per
#   *excerpt*; there is no per-token signal in the data to show. The prompt
#   therefore says "text<tab>activation" where the original says
#   "token<tab>activation", and describes what the neuron looks for in a
#   document rather than in a token. Restoring the original unit requires
#   re-extracting per-token activations, not a change to this file.
#
#   The zero-filtered block is emitted only when the excerpts actually contain
#   zeros, as in the original; with the current top-k extraction they never do,
#   so it is skipped rather than duplicating the first block.
#
# WARNING — anything in this section changes every explanation, and therefore
# every auto-interpretability number downstream. Version the prompt rather than
# editing it in place if you need to keep an earlier run reproducible.
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """We're studying neurons in a neural network. Each neuron looks for some particular kind of thing in a short document. Look at the parts of the document the neuron activates for and summarize in a single sentence what the neuron is looking for. Don't list examples of words.

The activation format is text<tab>activation, with each excerpt delimited by <start> and <end>. Activation values range from 0 to 10. A neuron finding what it's looking for is represented by a non-zero activation value. The higher the activation value, the stronger the match."""

EXPLANATION_PREFIX = "the main thing this neuron does is find"

# Three-shot priming, following the original's examples (community / medical
# conditions / present-participle verbs) at the excerpt granularity we have.
FEW_SHOT_EXAMPLES = [
    {
        "excerpts": [
            {"text": "The sense of togetherness in our town is strong.", "activation": 8},
            {"text": "A buoyant comedy about friendship and the truth that we're all in this together.", "activation": 7},
        ],
        "explanation": "phrases related to community"
    },
    {
        "excerpts": [
            {"text": "This could cause massive cardiac arrest if taken in large doses.", "activation": 9},
            {"text": "The patient was diagnosed with vertigo and opacity.", "activation": 6},
        ],
        "explanation": "words related to physical medical conditions"
    },
    {
        "excerpts": [
            {"text": "She is still disappearing and reappearing throughout the show.", "activation": 8},
            {"text": "The movie is warmly affecting and escaping the studio.", "activation": 5},
        ],
        "explanation": "present tense verbs ending in 'ing'"
    }
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def log(msg, level="INFO"):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] [{level}] {msg}", flush=True)


def normalize_activation(activation, max_activation):
    if max_activation <= 0:
        return 0
    normalized = (activation / max_activation) * 10
    return int(round(min(10, max(0, normalized))))


def _activation_block(pairs):
    """Render (text, activation) pairs as <start>…<end> delimited records."""
    return "\n".join(f"<start>\n{text}\t{act}\n<end>" for text, act in pairs)


def format_excerpts_for_prompt(excerpts, neuron_id, max_activation=None):
    """Format one neuron's excerpts in the Bills et al. (2023) layout."""
    pairs = []
    for ex in excerpts:
        if max_activation is not None:
            norm_act = normalize_activation(ex['activation'], max_activation)
        else:
            norm_act = int(ex['activation'])
        text = ex['text'][:200].replace('"', "'").replace('\n', ' ')
        pairs.append((text, norm_act))

    prompt = (
        f"Neuron {neuron_id}\n"
        f"Activations:\n{_activation_block(pairs)}\n"
    )

    # The original repeats the activations with the zeros stripped out, to focus
    # attention on what the neuron fires for. Only meaningful when zeros are
    # present; top-k extraction yields none, so the block is then omitted.
    nonzero = [(t, a) for t, a in pairs if a > 0]
    if nonzero and len(nonzero) < len(pairs):
        prompt += (
            f"\nSame activations, but with all zeros filtered out:\n"
            f"{_activation_block(nonzero)}\n"
        )

    prompt += f"\nExplanation of neuron {neuron_id} behavior: {EXPLANATION_PREFIX}"
    return prompt


def build_explain_prompt_with_fewshot(excerpts, feature_idx, max_activation):
    """Build multi-turn chat messages with 3 few-shot examples."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for i, example in enumerate(FEW_SHOT_EXAMPLES, 1):
        user_msg = format_excerpts_for_prompt(example["excerpts"], i, max_activation=None)
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": example["explanation"]})
    target_msg = format_excerpts_for_prompt(excerpts, feature_idx, max_activation)
    messages.append({"role": "user", "content": target_msg})
    return messages


# ---------------------------------------------------------------------------
# API call (with retry / backoff for rate limits)
# ---------------------------------------------------------------------------

def _chat_with_retry(client, deployment, messages, max_tokens, temperature,
                     max_retries=6, base_wait=10):
    """
    Call client.chat.completions.create with exponential backoff on 429/503.
    Waits: 10s, 20s, 40s, 80s, 160s, 320s  (capped at 5 min per attempt).
    """
    import openai as _openai
    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(
                model=deployment,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except (_openai.RateLimitError, _openai.APIStatusError) as e:
            # 429 or transient 5xx
            status = getattr(e, 'status_code', None)
            if status not in (429, 500, 502, 503, 504) and not isinstance(e, _openai.RateLimitError):
                raise
            wait = min(base_wait * (2 ** attempt), 300)
            log(f"    Rate limit / server error (attempt {attempt+1}/{max_retries}), "
                f"retrying in {wait}s…", level="WARN")
            time.sleep(wait)
    raise RuntimeError(f"Max retries ({max_retries}) exceeded for deployment '{deployment}'")


def generate_explanation(client, deployment, feature_idx, messages,
                         max_tokens=2000, temperature=0.0):
    """
    Generate a single explanation via Azure OpenAI.

    GPT-OSS is a reasoning model; the answer can appear in either
    `content` or `reasoning_content` depending on the API version.
    """
    try:
        start = time.time()
        response = _chat_with_retry(client, deployment, messages, max_tokens, temperature)
        elapsed = time.time() - start

        message = response.choices[0].message

        # Primary: content
        content = message.content

        # Fallback: reasoning_content (reasoning models)
        if not content:
            rc = (getattr(message, 'reasoning_content', None)
                  or (message.model_extra.get('reasoning_content') if hasattr(message, 'model_extra') else None)
                  or (message.model_dump().get('reasoning_content') if hasattr(message, 'model_dump') else None))
            if rc:
                log(f"  Feature {feature_idx}: content empty, falling back to reasoning_content "
                    f"(first 80 chars: {rc[:80]!r})", level="WARN")
                content = rc

        if not content:
            return None, elapsed, "Empty response from API"

        explanation = content.strip()

        # Strip reasoning preamble if the model returned chain-of-thought
        if 'response' in explanation.lower():
            parts = explanation.split('response')
            if len(parts) > 1:
                explanation = parts[-1].strip()

        # Keep only the first sentence/line
        if '.' in explanation:
            explanation = explanation.split('.')[0]
        if '\n' in explanation:
            explanation = explanation.split('\n')[0]

        return explanation, elapsed, None

    except Exception as e:
        import traceback
        return None, 0, f"{str(e)}: {traceback.format_exc()}"


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Auto-Interp Explanation Generation (Azure)")
    parser.add_argument('--input',      type=str, required=True, help='Input features JSON')
    parser.add_argument('--output',     type=str, required=True, help='Output explanations JSON')
    parser.add_argument('--deployment', type=str, default=None,
                        help='Azure deployment name (default: AZURE_OPENAI_DEPLOYMENT env var)')
    parser.add_argument('--max_tokens', type=int, default=500)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--test', action='store_true', help='Test mode: only 3 features')
    args = parser.parse_args()

    if not OPENAI_AVAILABLE:
        log("Error: openai package not available", level="ERROR")
        return

    log("=" * 60)
    log("AUTO-INTERPRETABILITY: EXPLANATION GENERATION (Azure)")
    if args.test:
        log(">>> TEST MODE ENABLED <<<", level="WARN")
    log("=" * 60)

    # Load features
    log(f"Loading features from {args.input}")
    with open(args.input) as f:
        features_data = json.load(f)

    features = features_data['features']
    if args.test:
        features = dict(list(features.items())[:3])
        log(f"  TEST MODE: Limited to {len(features)} features", level="WARN")
    else:
        log(f"  Loaded {len(features)} features")
    log(f"  Family: {features_data.get('family')}, Layer: {features_data.get('layer')}")

    # Connect
    client, deployment = make_azure_client(args.deployment)
    log(f"Connected to Azure — deployment: {deployment}")

    # Generate explanations
    log("")
    log(f"Generating explanations with deployment '{deployment}'")
    log("-" * 60)

    explanations = {}
    errors = 0
    total_time = 0

    for fid, finfo in tqdm(features.items(), desc="Explaining", ncols=80):
        excerpts = finfo['explain_excerpts']
        max_act  = finfo['max_activation']
        messages = build_explain_prompt_with_fewshot(excerpts, fid, max_act)

        explanation, elapsed, error = generate_explanation(
            client, deployment, fid, messages, args.max_tokens, args.temperature
        )
        total_time += elapsed

        if explanation:
            if explanation.lower().startswith(EXPLANATION_PREFIX.lower()):
                explanation = explanation[len(EXPLANATION_PREFIX):].strip()
            explanations[fid] = {'feature_idx': fid, 'explanation': explanation}
            if len(explanations) <= 3:
                log(f"  Feature {fid}: \"{explanation[:60]}...\"")
        else:
            errors += 1
            explanations[fid] = {'feature_idx': fid, 'explanation': f"[ERROR: {error}]"}
            log(f"  Feature {fid}: ERROR - {error}", level="WARN")

        time.sleep(0.05)  # minimal courtesy pause

    # Save
    output_data = {
        'family':     features_data.get('family'),
        'layer':      features_data.get('layer'),
        'sae_type':   features_data.get('sae_type'),
        'test_mode':  args.test,
        'deployment': deployment,
        'explanations': explanations,
    }
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)

    log("")
    log("=" * 60)
    log("EXPLANATION GENERATION SUMMARY")
    log("=" * 60)
    log(f"  Features processed : {len(explanations)}")
    log(f"  Errors             : {errors}")
    log(f"  Total API time     : {total_time:.1f}s")
    if explanations:
        log(f"  Avg time/feature   : {total_time/len(explanations):.2f}s")
    log(f"  Output             : {args.output}")
    log("=" * 60)


if __name__ == "__main__":
    main()
