"""
Generate SAEBench appendix tables (one per model × domain).

Each table* shows:
  Rows : layer × condition (Base, β=0, ProbeSAE)
  Cols : Layer | Cond | KL-Div Score | CE Loss Score | Expl. Var | Cossim | L0

Blue heatmap per column (normalised independently).
Higher = darker for score metrics; lower = darker for L0.

Requires in LaTeX preamble:
  \\usepackage[table]{xcolor}
  \\usepackage{booktabs}

Outputs:
  tables/saebench_llama_toxicity.tex
  tables/saebench_llama_sentiment.tex
  tables/saebench_gemma_toxicity.tex
  tables/saebench_gemma_sentiment.tex

Usage:
    python -m evaluation.generate_saebench_tables
"""

import json, os, math, os

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TABLES = [
    {
        "family": "llama", "domain": "toxicity",
        "model_label": "LLaMA-3.1-8B", "domain_label": "Toxicity",
        "layers": [16, 17, 18, 19],
        "src": "results/toxicity/llama_saebench.json",
        "out": "tables/saebench_llama_toxicity.tex",
        "label": "tab:app_saebench_llama_toxicity",
    },
    {
        "family": "llama", "domain": "sentiment",
        "model_label": "LLaMA-3.1-8B", "domain_label": "Sentiment",
        "layers": [16, 17, 18, 19],
        "src": "results/sentiment/llama_saebench.json",
        "out": "tables/saebench_llama_sentiment.tex",
        "label": "tab:app_saebench_llama_sentiment",
    },
    {
        "family": "gemma", "domain": "toxicity",
        "model_label": "Gemma-2-2B", "domain_label": "Toxicity",
        "layers": [13, 16, 24, 25],
        "src": "results/toxicity/gemma_saebench.json",
        "out": "tables/saebench_gemma_toxicity.tex",
        "label": "tab:app_saebench_gemma_toxicity",
    },
    {
        "family": "gemma", "domain": "sentiment",
        "model_label": "Gemma-2-2B", "domain_label": "Sentiment",
        "layers": [22, 23, 24, 25],
        "src": "results/sentiment/gemma_saebench.json",
        "out": "tables/saebench_gemma_sentiment.tex",
        "label": "tab:app_saebench_gemma_sentiment",
    },
]

COND_ORDER  = ["base", "b0", "ft", "gsae"]
COND_LABELS = {"base": "Base", "b0": r"$\beta\!=\!0$", "ft": "ProbeSAE", "gsae": "G-SAE"}

# Metrics to display: (json_key, header, invert)
METRICS = [
    ("kl_div_score",  r"\textbf{KL-Div}$\uparrow$", False),
    ("ce_loss_score", r"\textbf{CE}$\uparrow$",      False),
    ("cossim",        r"\textbf{Cossim}$\uparrow$",  False),
    ("mse",           r"\textbf{MSE}$\downarrow$",   True),
    ("l0",            r"$L_0$",                       True),
    ("l1",            r"$L_1$",                       True),
]

MIN_SHADE, MAX_SHADE = 4, 44

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load(path):
    with open(path) as f:
        return json.load(f)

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
    layers   = cfg["layers"]
    src_data = load(cfg["src"])

    # The G-SAE SAEBench run wrote a separate file with the same layout.
    gsae_src = cfg["src"].replace(".json", "_gsae.json")
    if os.path.exists(gsae_src):
        for layer, conds in load(gsae_src)["results"].items():
            src_data["results"].setdefault(layer, {}).update(conds)

    # Collect rows
    all_rows = []
    for layer in layers:
        for cond in COND_ORDER:
            row = {"layer": layer, "cond": cond}
            entry = src_data["results"].get(str(layer), {}).get(cond, {})
            for key, _, _ in METRICS:
                row[key] = entry.get(key)
            all_rows.append(row)

    # Per-metric shade lists
    shades = {}
    for key, _, invert in METRICS:
        shades[key] = normalise([r[key] for r in all_rows], invert=invert)

    # Column spec: ll + one c per metric
    col_spec = "ll|" + "c" * len(METRICS)

    caption = (
        r"\textbf{SAEBench Results --- "
        + cfg["model_label"] + r", " + cfg["domain_label"] + r".} "
        + r"Evaluated on The Pile (10k tokens). "
        + r"KL-Div and CE Loss scores measure how well the SAE preserves "
        + r"the model's predictive distribution (higher $=$ better). "
        + r"Colour intensity reflects relative performance within each column."
    )

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{5pt}")
    lines.append(r"\renewcommand{\arraystretch}{1.25}")
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")

    metric_header = r"\textbf{L} & \textbf{Cond}"
    for _, header, _ in METRICS:
        metric_header += f" & {header}"
    lines.append(metric_header + r" \\")
    lines.append(r"\midrule")

    row_idx = 0
    for li, layer in enumerate(layers):
        if li > 0:
            lines.append(r"\midrule")
        for ci, cond in enumerate(COND_ORDER):
            r = all_rows[row_idx]
            si = row_idx

            parts = []
            parts.append(f"L{layer}" if ci == 0 else "")
            parts.append(COND_LABELS[cond])

            for key, _, _ in METRICS:
                fmt = ".1f" if key == "l0" else ".3f"
                parts.append(colored(r[key], shades[key][si], fmt=fmt))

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
        "% Rerun evaluation/generate_saebench_tables.py\n"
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
