"""
Generate compact single-column heatmap tables for the paper.

One `table` (single column) per domain. Both models side by side.
Rows: 4 layers × 3 conditions.
Columns: L_llama | Cond | OOD_llama (mean + std) | R²_llama | L0_llama
                        | OOD_gemma (mean + std) | R²_gemma | L0_gemma | L_gemma

- No ID AUROC column
- OOD std shown in parentheses on second line within cell (\\makecell)
- Layer numbers on both sides (LLaMA left, Gemma right)
- Blue gradient per column (darker = better for AUROC/R², darker = lower for L0)

Requires in LaTeX preamble:
    \\usepackage[table]{xcolor}
    \\usepackage{makecell}

Outputs:
    tables/compact_toxicity.tex
    tables/compact_sentiment.tex

Usage:
    python -m evaluation.generate_compact_tables
"""

import json, math, os

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DOMAINS = {
    "toxicity": {
        "datasets":  ["hatecheck_en","hatecheck_es","hatecheck_it",
                      "hatecheck_fr","measuring_hate"],
        "models": {
            "llama": {
                "label":  "LLaMA-3.1-8B",
                "layers": [16, 17, 18, 19],
                "id":     "results/toxicity/llama_id.json",
                "ood":    "results/toxicity/llama_ood.json",
            },
            "gemma": {
                "label":  "Gemma-2-2B",
                "layers": [13, 16, 24, 25],
                "id":     "results/toxicity/gemma_id.json",
                "ood":    "results/toxicity/gemma_ood.json",
            },
        },
        "out": "tables/compact_toxicity.tex",
        "caption": (
            r"\textbf{OOD Results --- Toxicity.} "
            r"Mean OOD AUROC $\pm$ std across HateCheck EN/ES/IT/FR and MeasuringHate, "
            r"with reconstruction fidelity ($R^2$) and sparsity ($L_0$). "
            r"Colour intensity reflects relative performance within each column "
            r"(darker $=$ better for AUROC and $R^2$; darker $=$ lower for $L_0$). "
            r"Best OOD per layer in \textbf{bold}."
        ),
        "label": "tab:results_toxicity",
    },
    "sentiment": {
        "datasets":  ["amazon_en","amazon_de","amazon_es",
                      "amazon_fr","amazon_ja"],
        "models": {
            "llama": {
                "label":  "LLaMA-3.1-8B",
                "layers": [16, 17, 18, 19],
                "id":     "results/sentiment/llama_sentiment_id.json",
                "ood":    "results/sentiment/llama_sentiment_ood.json",
            },
            "gemma": {
                "label":  "Gemma-2-2B",
                "layers": [22, 23, 24, 25],
                "id":     "results/sentiment/gemma_sentiment_id.json",
                "ood":    "results/sentiment/gemma_sentiment_ood.json",
            },
        },
        "out": "tables/compact_sentiment.tex",
        "caption": (
            r"\textbf{OOD Results --- Sentiment.} "
            r"Mean OOD AUROC $\pm$ std across Amazon Reviews EN/DE/ES/FR/JA, "
            r"with $R^2$ and $L_0$. "
            r"Colour intensity reflects relative performance within each column "
            r"(darker $=$ better for AUROC and $R^2$; darker $=$ lower for $L_0$). "
            r"Best OOD per layer in \textbf{bold}."
        ),
        "label": "tab:results_sentiment",
    },
}

COND_ORDER  = ["base", "b0", "ft"]
COND_LABELS = {"base": "Base", "b0": r"$\beta\!=\!0$", "ft": "PSE"}  # PSE = ProbeSAE

MIN_SHADE = 4
MAX_SHADE = 44

# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load(path):
    with open(path) as f:
        return json.load(f)

def std(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    m = sum(vals) / n
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))

def get_ood_stats(ood_data, layer, cond, datasets, key="auroc"):
    """Return (mean, std) for a given metric across OOD datasets."""
    try:
        cond_data = ood_data["results"][str(layer)][cond]
    except (KeyError, TypeError):
        return None, None
    vals = [cond_data.get(ds, {}).get(key) for ds in datasets]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return sum(vals) / len(vals), std(vals)

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def normalise(values, invert=False):
    clean = [v for v in values if v is not None]
    if not clean or max(clean) == min(clean):
        return [MAX_SHADE if v is not None else None for v in values]
    lo, hi = min(clean), max(clean)
    result = []
    for v in values:
        if v is None:
            result.append(None)
            continue
        t = (v - lo) / (hi - lo)
        if invert:
            t = 1 - t
        result.append(int(MIN_SHADE + t * (MAX_SHADE - MIN_SHADE)))
    return result

def cell_ood(mean, sd, shade, fmt=".3f"):
    """Cell: mean on first line, (std) smaller on second line."""
    if mean is None:
        return "---"
    mean_s = f"{mean:{fmt}}"
    std_s  = f"{sd:{fmt}}" if sd is not None else "---"
    content = mean_s + r"\\" + r"{\tiny(" + std_s + r")}"
    cell_s  = r"\makecell[c]{" + content + r"}"
    if shade is not None:
        return r"\cellcolor{blue!" + str(shade) + r"}" + cell_s
    return cell_s

def cell_plain(value, shade, fmt=".3f"):
    if value is None:
        return "---"
    s = f"{value:{fmt}}"
    if shade is not None:
        return r"\cellcolor{blue!" + str(shade) + r"}" + s
    return s

# ---------------------------------------------------------------------------
# Table builder
# ---------------------------------------------------------------------------

def make_table(domain_cfg):
    datasets = domain_cfg["datasets"]
    caption  = domain_cfg["caption"]
    label    = domain_cfg["label"]
    families = list(domain_cfg["models"].keys())   # ["llama", "gemma"]

    # ------------------------------------------------------------------
    # Collect all values for normalisation
    # ------------------------------------------------------------------
    # Per row: (ood_mean, ood_std, r2, l0)
    rows = {}
    for fam in families:
        mcfg     = domain_cfg["models"][fam]
        ood_data = load(mcfg["ood"])
        rows[fam] = []
        for layer in mcfg["layers"]:
            layer_rows = []
            for cond in COND_ORDER:
                ood_m,  ood_s  = get_ood_stats(ood_data, layer, cond, datasets, "auroc")
                r2_m,   r2_s   = get_ood_stats(ood_data, layer, cond, datasets, "r2")
                l0_m,   l0_s   = get_ood_stats(ood_data, layer, cond, datasets, "l0")
                layer_rows.append((ood_m, ood_s, r2_m, r2_s, l0_m, l0_s))
            rows[fam].append(layer_rows)

    # Flat lists for normalisation (both models together)
    def flat(col_idx):
        v = []
        for fam in families:
            for lr in rows[fam]:
                for cr in lr:
                    v.append(cr[col_idx])
        return v

    sh_ood = normalise(flat(0), invert=False)
    sh_r2  = normalise(flat(2), invert=False)
    sh_l0  = normalise(flat(4), invert=True)

    n_conds = len(COND_ORDER)

    def shade_idx(fam_idx, li, ci):
        offset = sum(
            len(domain_cfg["models"][families[fi]]["layers"]) * n_conds
            for fi in range(fam_idx)
        )
        return offset + li * n_conds + ci

    # ------------------------------------------------------------------
    # LaTeX
    # col spec: l l | c c c | c c c r
    #   L_llama | Cond | OOD_llama R²_llama L0_llama | OOD_gemma R²_gemma L0_gemma | L_gemma
    # ------------------------------------------------------------------
    col_spec = r"ll|ccc|cccr"

    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{3pt}")
    lines.append(r"\renewcommand{\arraystretch}{1.3}")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")

    llama_label = domain_cfg["models"][families[0]]["label"]
    gemma_label = domain_cfg["models"][families[1]]["label"]
    lines.append(
        r" & & \multicolumn{3}{c|}{\textbf{" + llama_label + r"}}"
        r" & \multicolumn{3}{c}{\textbf{" + gemma_label + r"}} & \\"
    )
    lines.append(r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}")
    lines.append(
        r"\textbf{L} & \textbf{Cond}"
        r" & \textbf{OOD}$\uparrow$ & $R^2$$\uparrow$ & $L_0$"
        r" & \textbf{OOD}$\uparrow$ & $R^2$$\uparrow$ & $L_0$"
        r" & \textbf{L} \\"
    )
    lines.append(r"\midrule")

    n_llama = len(domain_cfg["models"][families[0]]["layers"])
    n_gemma = len(domain_cfg["models"][families[1]]["layers"])
    n_layers = max(n_llama, n_gemma)

    for li in range(n_layers):
        if li > 0:
            lines.append(r"\midrule")

        llama_layer = domain_cfg["models"][families[0]]["layers"][li] if li < n_llama else None
        gemma_layer = domain_cfg["models"][families[1]]["layers"][li] if li < n_gemma else None

        for ci, cond in enumerate(COND_ORDER):
            parts = []

            # Left layer label
            parts.append(f"L{llama_layer}" if ci == 0 and llama_layer else "")
            parts.append(COND_LABELS[cond])

            # LLaMA cells
            if li < n_llama:
                ood_m, ood_s, r2_m, r2_s, l0_m, l0_s = rows[families[0]][li][ci]
                si = shade_idx(0, li, ci)
                parts.append(cell_ood(ood_m, ood_s, sh_ood[si]))
                parts.append(cell_ood(r2_m,  r2_s,  sh_r2[si]))
                parts.append(cell_ood(l0_m,  l0_s,  sh_l0[si], fmt=".1f"))
            else:
                parts.extend(["", "", ""])

            # Gemma cells
            if li < n_gemma:
                ood_m, ood_s, r2_m, r2_s, l0_m, l0_s = rows[families[1]][li][ci]
                si = shade_idx(1, li, ci)
                parts.append(cell_ood(ood_m, ood_s, sh_ood[si]))
                parts.append(cell_ood(r2_m,  r2_s,  sh_r2[si]))
                parts.append(cell_ood(l0_m,  l0_s,  sh_l0[si], fmt=".1f"))
            else:
                parts.extend(["", "", ""])

            # Right layer label (Gemma)
            parts.append(f"L{gemma_layer}" if ci == 0 and gemma_layer else "")

            lines.append("  " + " & ".join(parts) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    header = (
        "% Auto-generated — do not edit by hand\n"
        "% Rerun evaluation/generate_compact_tables.py\n"
        "% Requires \\usepackage[table]{xcolor} and \\usepackage{makecell}\n\n"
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
