"""
Generate 4 full-width appendix tables (one per model × domain).

Each table* shows:
  Rows : layer × condition (Base, β=0, ProbeSAE, G-SAE)
  Cols : Layer | Cond | [per dataset: AUROC | R² | L0] × 5 datasets

No mean/Δ summary columns.
Blue heatmap normalised independently per (metric × dataset) column.

Requires in LaTeX preamble:
  \\usepackage[table]{xcolor}
  \\usepackage{booktabs}

Outputs:
  tables/appendix_llama_toxicity.tex
  tables/appendix_llama_sentiment.tex
  tables/appendix_gemma_toxicity.tex
  tables/appendix_gemma_sentiment.tex

Usage:
    python -m evaluation.generate_appendix_tables
"""

import json, math, os

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TABLES = [
    {
        "family": "llama", "domain": "toxicity",
        "model_label": "LLaMA-3.1-8B", "domain_label": "Toxicity",
        "layers": [16, 17, 18, 19],
        "datasets":   ["hatecheck_en","hatecheck_es","hatecheck_it",
                        "hatecheck_fr","measuring_hate"],
        "ds_labels":  ["HC-en", "HC-es", "HC-it", "HC-fr", "MH"],
        "ood":        "results/toxicity/llama_ood.json",
        "dense_ood":  "results/toxicity/llama_dense_ood.json",
        "out": "tables/appendix_llama_toxicity.tex",
        "label": "tab:app_llama_toxicity",
    },
    {
        "family": "llama", "domain": "sentiment",
        "model_label": "LLaMA-3.1-8B", "domain_label": "Sentiment",
        "layers": [16, 17, 18, 19],
        "datasets":   ["amazon_en","amazon_de","amazon_es",
                        "amazon_fr","amazon_ja"],
        "ds_labels":  ["Amz-en", "Amz-de", "Amz-es", "Amz-fr", "Amz-ja"],
        "ood":        "results/sentiment/llama_sentiment_ood.json",
        "dense_ood":  "results/sentiment/llama_dense_ood.json",
        "out": "tables/appendix_llama_sentiment.tex",
        "label": "tab:app_llama_sentiment",
    },
    {
        "family": "gemma", "domain": "toxicity",
        "model_label": "Gemma-2-2B", "domain_label": "Toxicity",
        "layers": [13, 16, 24, 25],
        "datasets":   ["hatecheck_en","hatecheck_es","hatecheck_it",
                        "hatecheck_fr","measuring_hate"],
        "ds_labels":  ["HC-en", "HC-es", "HC-it", "HC-fr", "MH"],
        "ood":        "results/toxicity/gemma_ood.json",
        "dense_ood":  "results/toxicity/gemma_dense_ood.json",
        "out": "tables/appendix_gemma_toxicity.tex",
        "label": "tab:app_gemma_toxicity",
    },
    {
        "family": "gemma", "domain": "sentiment",
        "model_label": "Gemma-2-2B", "domain_label": "Sentiment",
        "layers": [22, 23, 24, 25],
        "datasets":   ["amazon_en","amazon_de","amazon_es",
                        "amazon_fr","amazon_ja"],
        "ds_labels":  ["Amz-en", "Amz-de", "Amz-es", "Amz-fr", "Amz-ja"],
        "ood":        "results/sentiment/gemma_sentiment_ood.json",
        "dense_ood":  "results/sentiment/gemma_dense_ood.json",
        "out": "tables/appendix_gemma_sentiment.tex",
        "label": "tab:app_gemma_sentiment",
    },
]

COND_ORDER  = ["base", "b0", "ft", "gsae", "dense"]
COND_LABELS = {"base": "Base", "b0": r"$\beta\!=\!0$",
               "ft": "ProbeSAE", "gsae": "G-SAE", "dense": "Dense"}

MIN_SHADE, MAX_SHADE = 4, 44

# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load(path):
    with open(path) as f:
        return json.load(f)

def get_ds_metric(ood_data, layer, cond, ds, key):
    try:
        return ood_data["results"][str(layer)][cond][ds].get(key)
    except (KeyError, TypeError):
        return None

def get_dense_auroc(dense_data, layer, ds):
    try:
        return dense_data["results"][str(layer)][ds]["auroc"]
    except (KeyError, TypeError):
        return None

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def normalise(values, invert=False):
    """Return a ready-made \\gradientcelld prefix per value (None where absent).

    The diverging scale is centred on the midpoint of the block's range;
    `invert` swaps the end colours for metrics where lower is better.
    """
    clean = [v for v in values if v is not None]
    if not clean:
        return [None for _ in values]
    lo, hi = min(clean), max(clean)
    if hi - lo < 1e-4:
        # constant block (e.g. Top-k SAEs whose L0 is fixed at k): a gradient
        # would divide by zero and would carry no information anyway
        return [None for _ in values]
    worst, best = (hi, lo) if invert else (lo, hi)
    return [None if v is None else
            (r"\gradientcell{%.4f}{%.4f}{%.4f}{softpurple}{70}" % (v, worst, best))
            for v in values]


def colored(val, shade, fmt=".3f"):
    if val is None:
        return "---"
    s = f"{val:{fmt}}"
    if shade is None:
        return s
    return shade + s

# ---------------------------------------------------------------------------
# Table builder
# ---------------------------------------------------------------------------

def make_table(cfg):
    datasets   = cfg["datasets"]
    ds_labels  = cfg["ds_labels"]
    layers     = cfg["layers"]
    n_ds       = len(datasets)
    ood_data   = load(cfg["ood"])
    dense_data = load(cfg["dense_ood"])

    # G-SAE was evaluated after the original sweep; its per-dataset numbers live
    # in a separate file with the same layout (see evaluation/merge_gsae_ood.py).
    gsae_path = f"results/{cfg['domain']}/{cfg['family']}_ood_gsae.json"
    if os.path.exists(gsae_path):
        gsae_data = load(gsae_path)
        for layer, conds in gsae_data["results"].items():
            ood_data["results"].setdefault(layer, {}).update(conds)

    # ------------------------------------------------------------------
    # Collect values: one dict per (layer, cond) row
    # dense rows only carry auroc; r2/l0 are None
    # ------------------------------------------------------------------
    all_rows = []
    for layer in layers:
        for cond in COND_ORDER:
            row = {"layer": layer, "cond": cond}
            if cond == "dense":
                for ds in datasets:
                    row[f"auroc_{ds}"] = get_dense_auroc(dense_data, layer, ds)
                    row[f"r2_{ds}"]    = None
                    row[f"l0_{ds}"]    = None
            else:
                for ds in datasets:
                    row[f"auroc_{ds}"] = get_ds_metric(ood_data, layer, cond, ds, "auroc")
                    row[f"r2_{ds}"]    = get_ds_metric(ood_data, layer, cond, ds, "r2")
                    row[f"l0_{ds}"]    = get_ds_metric(ood_data, layer, cond, ds, "l0")
            all_rows.append(row)

    # ------------------------------------------------------------------
    # Per-(metric, dataset) shade lists — independent normalisation
    # Dense AUROC is included so the gradient spans all 4 conditions
    # ------------------------------------------------------------------
    sh_auroc = {ds: normalise([r[f"auroc_{ds}"] for r in all_rows]) for ds in datasets}
    sh_r2    = {ds: normalise([r[f"r2_{ds}"]    for r in all_rows]) for ds in datasets}
    sh_l0    = {ds: normalise([r[f"l0_{ds}"]    for r in all_rows], invert=True) for ds in datasets}

    # ------------------------------------------------------------------
    # LaTeX
    # col spec: ll | (ccc|) × (n_ds-1) | ccc
    # ------------------------------------------------------------------
    ds_group   = "ccc"
    inner_cols = (ds_group + "|") * (n_ds - 1) + ds_group
    col_spec   = f"ll|{inner_cols}"

    caption = (
        r"\textbf{Full OOD Results --- "
        + cfg["model_label"] + r", " + cfg["domain_label"] + r".} "
        + r"AUROC, reconstruction fidelity ($R^2$) and sparsity ($L_0$) "
        + r"for each OOD dataset. "
        + r"The \emph{Dense} row shows the faithfulness upper bound "
        + r"(logistic probe on raw residual-stream activations; no $R^2$ or $L_0$). "
        + r"Colour intensity reflects relative performance within each "
        + r"(metric, dataset) column "
        + r"(darker $=$ better for AUROC and $R^2$; darker $=$ lower for $L_0$)."
    )

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\scriptsize")
    lines.append(r"\setlength{\tabcolsep}{2pt}")
    lines.append(r"\renewcommand{\arraystretch}{1.2}")
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")

    # ---- Dataset-level header ----
    ds_header_parts = [" & "]  # skip Layer + Cond cols
    for i, dl in enumerate(ds_labels):
        sep = r"c|" if i < n_ds - 1 else "c"
        ds_header_parts.append(f"\\multicolumn{{3}}{{{sep}}}{{\\textbf{{{dl}}}}}")
    lines.append(" & ".join(ds_header_parts) + r" \\")

    # cmidrule under each dataset group
    cmidrule_parts = []
    for i in range(n_ds):
        c_start = 3 + i * 3
        c_end   = c_start + 2
        cmidrule_parts.append(f"\\cmidrule(lr){{{c_start}-{c_end}}}")
    lines.append("".join(cmidrule_parts))

    # ---- Metric-level header ----
    metric_header = r"\textbf{L} & \textbf{Cond}"
    for _ in ds_labels:
        metric_header += r" & \textbf{AUC}$\uparrow$ & $R^2$$\uparrow$ & $L_0$"
    lines.append(metric_header + r" \\")
    lines.append(r"\midrule")

    # ---- Data rows ----
    row_idx = 0
    for li, layer in enumerate(layers):
        if li > 0:
            lines.append(r"\midrule")

        for ci, cond in enumerate(COND_ORDER):
            r = all_rows[row_idx]
            si = row_idx

            # Thin rule separating Dense from SAE conditions
            if cond == "dense":
                lines.append(r"\cmidrule(lr){2-" + str(2 + n_ds * 3) + r"}")

            parts = []
            parts.append(f"L{layer}" if ci == 0 else "")
            parts.append(COND_LABELS[cond])

            for ds in datasets:
                parts.append(colored(r[f"auroc_{ds}"], sh_auroc[ds][si]))
                parts.append(colored(r[f"r2_{ds}"],    sh_r2[ds][si]))
                parts.append(colored(r[f"l0_{ds}"],    sh_l0[ds][si], fmt=".1f"))

            lines.append("  " + " & ".join(parts) + r" \\")
            row_idx += 1

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    # ACL formatting guidelines: table captions go below the table
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{cfg['label']}}}")
    lines.append(r"\end{table*}")

    header = (
        "% Auto-generated — do not edit by hand\n"
        "% Rerun evaluation/generate_appendix_tables.py\n"
        "% Requires \\usepackage[table]{xcolor} and \\usepackage{booktabs}\n\n"
    )
    return header + "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs("tables", exist_ok=True)
    for cfg in TABLES:
        tex = make_table(cfg)
        with open(cfg["out"], "w") as f:
            f.write(tex)
        print(f"  → {cfg['out']}")
    print("Done.")

if __name__ == "__main__":
    main()
