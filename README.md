# Addressing the Concept Faithfulness Gap through Probe-Guided Sparse Autoencoders

**Accepted to [Findings of the Association for Computational Linguistics: EMNLP 2026](https://openreview.net/forum?id=mthcFoe0g6).**

**ProbeSAE** takes an SAE you already have (GemmaScope, LlamaScope, …) and fine-tunes it so that a
**sparse probe read off its features** recovers as much of a target concept — toxicity,
sentiment, … — as a **dense probe on the raw residual stream**, without giving up
interpretability, sparsity, or general reconstruction quality.

That difference, dense-probe AUROC minus sparse-probe AUROC, is the **concept faithfulness gap**.
Closing it is what this repository does.

---

## Why you might want this

SAE features are widely used as the unit of analysis in interpretability work — but Kantamneni et
al. (2025, *Are Sparse Autoencoders Useful? A Case Study in Sparse Probing*) showed that they
systematically **underperform dense probes** on the very concepts they are meant to expose. If
your pipeline draws conclusions from SAE features, that gap is a silent confound.

ProbeSAE closes it with a post-hoc fine-tune of the SAE alone. **The language model is never
touched, and your general-purpose SAE is preserved** — ProbeSAE produces an adapted copy.

---

## Quickstart

### 1. Install

Python 3.10+. Install PyTorch matching your CUDA driver first, then the rest:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

```bash
pip install -r requirements.txt
```

### 2. Get a checkpoint

Either download one of ours (see [Checkpoints](#checkpoints)) or train your own
(see [Train on your own concept](#train-on-your-own-concept)).

### 3. Use it

A ProbeSAE checkpoint loads like any other SAE. `encode` gives you the sparse features; you fit
whatever probe you like on top of them:

```python
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from probesae.models.load_sae import load_sae

# handles base and fine-tuned checkpoints, JumpReLU and TopK alike
sae = load_sae("gemma", layer=24,
               checkpoint_path="models/toxicity/gemma/gemma_L24_B1.0_N100000.pt")

d = torch.load("data_raw/gemma/gemma_probe_8k_L24.pt", weights_only=False)
x, y = d["activations"].float(), d["labels"].numpy()      # (8000, 2304), (8000,)

with torch.no_grad():
    z = sae.encode(x).numpy()                             # (8000, 16384) sparse features

probe = LogisticRegression(max_iter=1000).fit(z[:6000], y[:6000])
print("sparse-probe AUROC:", roc_auc_score(y[6000:], probe.decision_function(z[6000:])))
```

Swap in the base SAE (`sae_checkpoints/gemma_2b_L24/sae.pt`) and re-run: on this split you
should get about `0.795` against ProbeSAE's `0.866`. Note that this is the *in-distribution*
probe split, where the base SAE roughly matches the dense probe already (`0.796`). The
faithfulness gap — the sparse probe falling behind the dense one — is an out-of-distribution
effect; `evaluation/run_gemma_sentiment_eval.py` and its siblings measure it properly.

The evaluation harness always **refits** the probe on the SAE features rather than reusing the
head learned during training: that head shapes the dictionary, it is not the artefact you deploy.
This is also why the LLaMA checkpoints store SAE weights only.

---

## The method

ProbeSAE fine-tunes a pretrained SAE with a joint objective:

```
L = MSE(x, x̂)  +  λ · ‖z‖₀  +  β_c · BCE(σ(wᵀz + b), y)
```

`z` are the sparse activations, `λ` the sparsity term (structural for JumpReLU and TopK, so
`λ = 0` in all our runs), and `w` a linear probe head read over the **whole** sparse code. The
last term is the only addition to a standard SAE objective, and it is what makes the difference:
an otherwise identical fine-tune with `β_c = 0` — same data, same steps, no probe — recovers far
less of the gap *and* degrades auto-interpretability.

Core implementation: [`probesae/models/task_guided_sae.py`](probesae/models/task_guided_sae.py).

---

## What's in the box

| Model | SAE family | Architecture | Features | Layers |
|-------|-----------|--------------|----------|--------|
| Gemma-2-2B | GemmaScope | JumpReLU | 16,384 | 13, 16, 22–25 |
| LLaMA-3.1-8B | LlamaScope | TopK (k=50) | 32,768 | 16–19 |

| Domain | Training data | Out-of-distribution evaluation |
|--------|--------------|-------------------------------|
| Toxicity | ToxiGen (100k balanced) | HateCheck EN/ES/IT/FR, MeasuringHate |
| Sentiment | Sentiment140 (100k balanced) | Amazon Reviews EN/DE/FR/ES/JA |

Four SAE conditions are trained and evaluated side by side, plus a dense-probe ceiling:

| Condition | What it is | Why it's there |
|-----------|-----------|----------------|
| `base` | the pretrained SAE, untouched | starting point |
| `b0` | the same fine-tune with `β_c = 0` | separates probe guidance from mere exposure to task data |
| `ft` | **ProbeSAE** | the method |
| `gsae` | G-SAE (Härle et al., 2026), one reserved latent conditioned on the label | a supervised-SAE baseline, retrained here under matched conditions |
| `dense` | logistic probe on raw activations | the faithfulness ceiling |

Training is **English only**; all OOD evaluation is cross-lingual.

---

## How do I…

| …do this? | Run this |
|-----------|----------|
| pick which layers to fine-tune | `python -m training.layer_selection --model google/gemma-2-2b --data_dir ./data --save_name sweep_gemma_tox` |
| train ProbeSAE on one layer | `python -m training.train_gemma_jumprelu --layer 24 --beta_class 1 --train_samples 100000 --epochs 5 --ckpt_path models/toxicity/gemma/gemma_L24_B1.0_N100000.pt` |
| train every condition | see [Reproducing the paper](#reproducing-the-paper) |
| measure the faithfulness gap | `python -m evaluation.run_gemma_sentiment_eval` |
| check I haven't broken the SAE | `python -m evaluation.run_saebench --family gemma --domain toxicity` |
| test causal control | `python -m evaluation.run_step5` |
| explain features in natural language | `python -m autointerp.run_autointerp --top_k 50 --workers 10` |
| check the gain isn't probe-specific | `python -m evaluation.run_linear_probes --all` |
| rebuild the paper's tables | `python -m evaluation.generate_tables --domain toxicity --model gemma` |

Most runners take `--gpu_id` and `--layers`; add `--help` to any of them.

---

## Train on your own concept

Nothing in the objective is specific to toxicity or sentiment. You need:

1. **A binary-labelled dataset.** Around 10k examples sufficed in every setting we tried; we used
   100k.
2. **A pretrained SAE** for the layer you care about, plus cached residual-stream activations for
   your data at that layer (`data/extract_activations.py`). The cache format is a dict with
   `activations` `(n, d_model)` and `labels` `(n,)`.
3. **A layer choice.** `training/layer_selection.py` sweeps a dense probe over every layer and
   ranks them; we take the top four.
4. **A `β_c`.** Grid-search it (`training/run_grid.py --family gemma`). Larger `β_c` buys AUROC
   and costs sparsity and reconstruction. Our selected configurations were typically
   `β_c ∈ {1, 5}` with `N = 100k` and 5 epochs, but layers whose baseline probe AUROC is weaker
   needed more pressure (up to `β_c = 50` on Gemma toxicity L24).

The head is sigmoid + BCE, so multi-class extends mechanically to softmax + CE — untested.

---

## Reproducing the paper

Every script writes granular JSON under `results/`. Aggregation into paper tables happens **only**
in the `evaluation/generate_*.py` scripts, as a final step — nothing in between writes means or
summaries.

| Step | Command | Output |
|------|---------|--------|
| 1. Data | `python -m data.prepare_toxicity` · `data.prepare_sentiment` · `data.prepare_ood --family gemma` | `data/`, `data_raw/` |
| 2. Activations | `python -m data.extract_gemma_activations` (and the per-cell variants) | `data_raw/{family}/*.pt` |
| 3. Layer selection | `python -m training.layer_selection --model … --save_name …` | `results/sweeps/*.csv` |
| 4. Grid search | `python -m training.run_grid --family gemma` · `training.run_gemma_sentiment_grid` | `results/{domain}/grid_{family}.json` |
| 5. Final training | `python -m training.run_final` · `training.run_gemma_sentiment_final` | `models/{domain}/{family}/*.pt` |
| 5b. G-SAE baseline | `python -m training.run_gsae` | `models/{domain}/{family}/*_GSAE.pt` |
| 6. ID + OOD | `python -m evaluation.run_gemma_sentiment_eval` · `run_llama_sentiment_eval` · `run_step3` | `results/{domain}/{family}_{id,ood}.json` |
| 6b. G-SAE metrics | `python -m evaluation.run_recon_metrics --all` then `evaluation.merge_gsae_ood` | `results/{domain}/{family}_ood_gsae.json` |
| 6c. Probe control | `python -m evaluation.run_linear_probes --all` | `results/{domain}/*_linear_probes.json` |
| 7. SAEBench | `python -m evaluation.run_saebench --family gemma --domain toxicity` | `results/{domain}/{family}_saebench.json` |
| 8. Causal | `python -m evaluation.run_step5` · `run_steering --family … --domain …` · `merge_gsae_causal` | `results/{domain}/{family}_causal*.json` |
| 9. FMS | `python -m evaluation.run_fms --family gemma --domain toxicity` | `results/{domain}/{family}_fms.json` |
| 10. Auto-interp | `python -m autointerp.run_autointerp --top_k 50 --workers 10` | `results/{domain}/{family}_autointerp/` |
| 11. Tables | `python -m evaluation.generate_tables --domain … --model …` · `generate_appendix_tables` | `tables/*.tex` |

Selected layers: Gemma toxicity L13/L16/L24/L25 · Gemma sentiment L22/L23/L24/L25 ·
LLaMA toxicity and sentiment L16/L17/L18/L19. Splits use seed 42 throughout.

Steps 1–9 need one GPU (everything was run on an NVIDIA A6000, 48 GB). Step 10 needs an LLM
endpoint.

---

## Auto-interpretability

Explanations are generated from a feature's highest-activating examples, then scored two ways: by
**simulation recall** (can the explanation predict which held-out snippets activate the feature?)
and by **embedding similarity**. The explainer follows Bills et al. (2023), *Language models can
explain neurons in language models*: the same `<start>`/`<end>` delimited records, the same
zero-filtered repetition, the same `Explanation of neuron N behavior:` line and
`the main thing this neuron does is find` completion prefix, the same 0–10 normalisation against
the feature maximum, three-shot priming, and temperature 0.

> **One difference — the activation unit.** The original pairs each *token* of a document with
> its own activation. Our classification setup reads the residual stream at the final token, so
> the extractor stores a single activation per *excerpt* and there is no per-token signal to
> show. The prompt says `text<tab>activation` where the original says `token<tab>activation`.
> Restoring the original unit means re-extracting per-token activations, not editing the prompt.

Azure OpenAI and a self-hosted vLLM server are both supported; set `VLLM_API_URL` for the latter.
Credentials go in `.env` (git-ignored):

```bash
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=...
AZURE_OPENAI_DEPLOYMENT=...      # we used gpt-oss-120b
# or, for a local server:
VLLM_API_URL=http://<head_node>:8000/v1
```

The pipeline is resumable — each stage checks for complete output before running. 50 features are
analysed per SAE (top-50 by mean activation magnitude, matching the LLaMA TopK `k = 50`).

SLURM job scripts are in `scripts/` (`autointerp.sbatch`, `embedding_score.sbatch`, `vllm.sbatch`);
replace `[YOUR_HPC_ACCOUNT]` before submitting.

---

## Checkpoints

**Pretrained SAEs.** GemmaScope: `python data/download_gemma_saes.py`. LlamaScope: download from
[fnlp/LlamaScope](https://huggingface.co/fnlp/LlamaScope). Place them as:

```
sae_checkpoints/
  gemma_2b_L{layer}/sae.pt
  llama_8b_L{layer}_LXR/sae.pt
```

**Fine-tuned checkpoints.** Published at
[serino28/probesae-checkpoints](https://huggingface.co/serino28/probesae-checkpoints). Layout:

```
models/{domain}/{family}/
  {family}_L{layer}_B{beta}_N{samples}[_E{epochs}].pt   # ProbeSAE (β>0) and β=0
  {family}_L{layer}_GSAE.pt                             # G-SAE baseline
```

---

## Repository map

```
probesae/     core library — TaskGuidedSAE, SAE loading (JumpReLU + TopK), shared metrics
training/     layer selection, per-cell training scripts, grid-search and final-run launchers
              configs/  one hyperparameter config per (model, domain)
data/         dataset preparation, OOD splits, activation extraction, SAE download
evaluation/   ID/OOD, SAEBench, causal ablation and steering, FMS, the linear-probe control,
              the G-SAE merges, and the generate_*.py table builders
grid_search/  per-configuration hyperparameter results as CSV (16 layers x 36 configs),
              with index.csv listing each layer's base-SAE reference metrics
autointerp/   feature extraction → explanation → recall and embedding scoring
scripts/      SLURM job scripts, HuggingFace upload, model card
```

Large artefacts are deliberately not tracked: activations (`data_raw/`), SAE and fine-tuned
checkpoints, and raw result JSONs. The scripts regenerate all of them.

---

## License

Apache-2.0. See [LICENSE](LICENSE).

---

## Citation

Accepted to the Findings of the Association for Computational Linguistics: EMNLP 2026
(notified 24 August 2026). OpenReview: <https://openreview.net/forum?id=mthcFoe0g6>.

```bibtex
@inproceedings{probesae2026,
  title     = {Addressing the Concept Faithfulness Gap through Probe-Guided Sparse Autoencoders},
  author    = {Malandri, Lorenzo and Mercorio, Fabio and Serino, Antonio},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year      = {2026},
  url       = {https://openreview.net/forum?id=mthcFoe0g6}
}
```

Swap in the ACL Anthology entry once the proceedings are published.

Experiments were run on the Leonardo supercomputer with the support of CINECA — Italian Super
Computing Resource Allocation, class C project IsCc9_MI-PLE (HP10CIQUBQ).
