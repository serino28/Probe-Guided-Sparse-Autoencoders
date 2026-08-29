"""
Generate full-width OOD AUROC tables for the paper.

Two table* environments, one per domain (toxicity, sentiment).
Rows: model header → layer → condition (Base, β=0, ProbeSAE)
Columns: 5 OOD datasets + Mean + Δ(ProbeSAE − β=0)

Outputs:
    tables/ood_toxicity.tex
    tables/ood_sentiment.tex

Usage:
    python -m evaluation.generate_ood_tables
"""

import json, os

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DOMAINS = {
    "toxicity": {
        "datasets":   ["hatecheck_en", "hatecheck_es", "hatecheck_it",
                        "hatecheck_fr", "measuring_hate"],
        "ds_labels":  ["HC-en", "HC-es", "HC-it", "HC-fr", "MH"],
        "models": {
            "llama": {"label": "LLaMA-3.1-8B", "layers": [16,17,18,19],
                      "ood": "results/toxicity/llama_ood.json"},
            "gemma": {"label": "Gemma-2-2B",   "layers": [13,16,24,25],
                      "ood": "results/toxicity/gemma_ood.json"},
        },
        "out": "tables/ood_toxicity.tex",
        "caption": (
            r"\textbf{OOD AUROC --- Toxicity.} "
            r"Results on five held-out hate-speech datasets "
            r"(HateCheck EN/ES/IT/FR and MeasuringHate). "
            r"$\Delta$ denotes ProbeSAE$-\beta\!=\!0$, "
            r"isolating the contribution of the classification signal. "
            r"Best mean AUROC per layer in \textbf{bold}."
        ),
        "label": "tab:ood_toxicity",
    },
    "sentiment": {
        "datasets":   ["amazon_en", "amazon_de", "amazon_es",
                        "amazon_fr", "amazon_ja"],
        "ds_labels":  ["Amz-en", "Amz-de", "Amz-es", "Amz-fr", "Amz-ja"],
        "models": {
            "llama": {"label": "LLaMA-3.1-8B", "layers": [16,17,18,19],
                      "ood": "results/sentiment/llama_sentiment_ood.json"},
            "gemma": {"label": "Gemma-2-2B",   "layers": [22,23,24,25],
                      "ood": "results/sentiment/gemma_sentiment_ood.json"},
        },
        "out": "tables/ood_sentiment.tex",
        "caption": (
            r"\textbf{OOD AUROC --- Sentiment.} "
            r"Results on five Amazon Reviews datasets "
            r"(EN/DE/ES/FR/JA). "
            r"$\Delta$ denotes ProbeSAE$-\beta\!=\!0$. "
            r"Best mean AUROC per layer in \textbf{bold}."
        ),
        "label": "tab:ood_sentiment",
    },
}

COND_ORDER  = ["base", "b0", "ft"]
COND_LABELS = {"base": "Base", "b0": r"$\beta\!=\!0$", "ft": r"\textbf{ProbeSAE}"}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load(path):
    with open(path) as f:
        return json.load(f)

def fmt(v):
    return f"{v:.3f}" if v is not None else "---"

def bold(s):
    return r"\textbf{" + s + r"}"

def get_auroc(ood_data, layer, cond, ds):
    try:
        return ood_data["results"][str(layer)][cond][ds]["auroc"]
    except (KeyError, TypeError):
        return None

def mean_auroc(ood_data, layer, cond, datasets):
    vals = [get_auroc(ood_data, layer, cond, ds) for ds in datasets]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None

# ---------------------------------------------------------------------------
# Table builder
# ---------------------------------------------------------------------------

def make_table(domain_cfg):
    datasets  = domain_cfg["datasets"]
    ds_labels = domain_cfg["ds_labels"]
    n_ds      = len(datasets)
    caption   = domain_cfg["caption"]
    label     = domain_cfg["label"]

    ncols = 2 + n_ds + 2  # layer + cond + datasets + mean + delta
    col_spec = r"ll|" + "c" * n_ds + r"|cc"

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")

    # Header row
    ds_header = " & ".join(f"\\textbf{{{d}}}" for d in ds_labels)
    lines.append(
        r" & & " + ds_header +
        r" & \textbf{Mean} & \textbf{$\Delta$} \\"
    )

    first_model = True
    for family, mcfg in domain_cfg["models"].items():
        ood_data = load(mcfg["ood"])
        layers   = mcfg["layers"]

        # Model separator + header
        if not first_model:
            lines.append(r"\midrule")
        lines.append(
            r"\midrule"
            if first_model else ""
        )
        lines.append(
            r"\multicolumn{" + str(ncols) + r"}{l}"
            r"{\textit{" + mcfg["label"] + r"}} \\"
        )
        lines.append(r"\midrule")
        first_model = False

        for li, layer in enumerate(layers):
            if li > 0:
                lines.append(r"\midrule")

            # Compute means for all conditions to find best
            means = {c: mean_auroc(ood_data, layer, c, datasets) for c in COND_ORDER}
            best_mean = max((v for v in means.values() if v is not None), default=None)

            # b0 mean for Δ computation
            mean_b0 = means.get("b0")
            mean_ft = means.get("ft")

            for ci, cond in enumerate(COND_ORDER):
                per_ds = [get_auroc(ood_data, layer, cond, ds) for ds in datasets]
                m      = means[cond]

                # Format per-dataset values
                ds_vals = " & ".join(fmt(v) for v in per_ds)

                # Mean: bold if best
                mean_s = fmt(m)
                if m is not None and best_mean is not None and abs(m - best_mean) < 1e-9:
                    mean_s = bold(mean_s)

                # Delta (only for ft row)
                if cond == "ft" and mean_ft is not None and mean_b0 is not None:
                    delta = mean_ft - mean_b0
                    sign  = "+" if delta >= 0 else ""
                    delta_s = f"{sign}{delta:.3f}"
                    if delta > 0:
                        delta_s = bold(delta_s)
                else:
                    delta_s = ""

                # Layer label only on first condition row
                layer_s = f"L{layer}" if ci == 0 else ""
                cond_s  = COND_LABELS[cond]

                lines.append(
                    f"  {layer_s} & {cond_s} & {ds_vals} & {mean_s} & {delta_s} \\\\"
                )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    header = (
        "% Auto-generated — do not edit by hand\n"
        "% Rerun evaluation/generate_ood_tables.py\n\n"
    )
    return header + "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs("tables", exist_ok=True)
    for domain, cfg in DOMAINS.items():
        tex = make_table(cfg)
        with open(cfg["out"], "w") as f:
            f.write(tex)
        print(f"  → {cfg['out']}")
    print("Done.")

if __name__ == "__main__":
    main()
