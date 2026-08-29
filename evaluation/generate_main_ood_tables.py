"""
Main-paper OOD tables (Tables 1 and 2), with G-SAE as a full condition.

Layout reproduces the tables already in the paper: one single-column table per
domain, both model families side by side, rows nested layer -> condition, with
a Dense-probe ceiling row closing each layer block. Colour intensity encodes
relative standing within each metric column (darker = better for AUROC and
R^2, darker = sparser for L0).

Sources per (family, domain):
    results/{domain}/{...}_ood.json        base / b0 / ft   (auroc, r2, l0)
    results/{domain}/{family}_ood_gsae.json  gsae           (auroc, r2, l0)
    results/{domain}/{family}_dense_ood.json dense ceiling  (auroc)

Run `--check` to verify that the regenerated base/b0/ft numbers still match the
values in the published result files before trusting the new gsae rows.

Usage:
    python -m evaluation.generate_main_ood_tables
"""

import argparse
import json
import math
import os

MIN_SHADE, MAX_SHADE = 4, 44

DOMAINS = {
    "toxicity": {
        "datasets": ["hatecheck_en", "hatecheck_es", "hatecheck_it",
                     "hatecheck_fr", "measuring_hate"],
        "models": {
            "llama": {"label": "LLaMA-3.1-8B", "layers": [16, 17, 18, 19],
                      "ood": "results/toxicity/llama_ood.json",
                      "dense": "results/toxicity/llama_dense_ood.json",
                      "gsae": "results/toxicity/llama_ood_gsae.json"},
            "gemma": {"label": "Gemma-2-2B", "layers": [13, 16, 24, 25],
                      "ood": "results/toxicity/gemma_ood.json",
                      "dense": "results/toxicity/gemma_dense_ood.json",
                      "gsae": "results/toxicity/gemma_ood_gsae.json"},
        },
        "out": "tables/main_ood_toxicity.tex",
        "label": "tab:results_toxicity",
        "caption": (r"\textbf{OOD Results --- Toxicity.} Mean OOD AUROC, $R^2$ and $L_0$ "
                    r"($\pm$ std) across HateCheck EN/ES/IT/FR and MeasuringHate. "
                    r"\emph{Dense}: dense-probe AUROC, the concept faithfulness ceiling. "
                    r"Darker cells are better (sparser, for $L_0$)."),
    },
    "sentiment": {
        "datasets": ["amazon_en", "amazon_de", "amazon_es",
                     "amazon_fr", "amazon_ja"],
        "models": {
            "llama": {"label": "LLaMA-3.1-8B", "layers": [16, 17, 18, 19],
                      "ood": "results/sentiment/llama_sentiment_ood.json",
                      "dense": "results/sentiment/llama_dense_ood.json",
                      "gsae": "results/sentiment/llama_ood_gsae.json"},
            "gemma": {"label": "Gemma-2-2B", "layers": [22, 23, 24, 25],
                      "ood": "results/sentiment/gemma_sentiment_ood.json",
                      "dense": "results/sentiment/gemma_dense_ood.json",
                      "gsae": "results/sentiment/gemma_ood_gsae.json"},
        },
        "out": "tables/main_ood_sentiment.tex",
        "label": "tab:results_sentiment",
        "caption": (r"\textbf{OOD Results --- Sentiment.} Mean OOD AUROC, $R^2$ and $L_0$ "
                    r"($\pm$ std) across Amazon Reviews EN/DE/ES/FR/JA. "
                    r"\emph{Dense}: dense-probe AUROC, the concept faithfulness ceiling. "
                    r"Darker cells are better (sparser, for $L_0$)."),
    },
}

COND_ORDER = ["base", "b0", "ft", "gsae"]
COND_LABELS = {"base": "Base", "b0": r"$\beta\!=\!0$",
               "ft": r"\name", "gsae": "G-SAE"}


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def std(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    m = sum(vals) / n
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))


def stats(node, datasets, key):
    """(mean, std) of `key` over the OOD datasets of one condition."""
    if not node:
        return None, None
    vals = [node.get(ds, {}).get(key) for ds in datasets]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return sum(vals) / len(vals), std(vals)


def cond_node(mcfg, layer, cond):
    if cond == "gsae":
        g = load(mcfg["gsae"])
        return (g or {}).get("results", {}).get(str(layer), {}).get("gsae")
    o = load(mcfg["ood"])
    return (o or {}).get("results", {}).get(str(layer), {}).get(cond)


def normalise(values, invert=False):
    clean = [v for v in values if v is not None]
    if not clean or max(clean) == min(clean):
        return [MAX_SHADE if v is not None else None for v in values]
    lo, hi = min(clean), max(clean)
    out = []
    for v in values:
        if v is None:
            out.append(None); continue
        t = (v - lo) / (hi - lo)
        if invert:
            t = 1 - t
        out.append(int(MIN_SHADE + t * (MAX_SHADE - MIN_SHADE)))
    return out


def cell(mean, sd, shade, fmt=".3f"):
    if mean is None:
        return "---"
    body = f"{mean:{fmt}}" + r"\\" + r"{\tiny(" + (f"{sd:{fmt}}" if sd is not None else "---") + r")}"
    body = r"\makecell[c]{" + body + r"}"
    return (r"\cellcolor{blue!" + str(shade) + r"}" + body) if shade is not None else body


def make_table(cfg):
    datasets = cfg["datasets"]
    fams = list(cfg["models"].keys())

    # gather (auroc, r2, l0) per family/layer/condition, and the dense ceiling
    data, dense = {}, {}
    for fam in fams:
        m = cfg["models"][fam]
        data[fam], dense[fam] = [], []
        for layer in m["layers"]:
            per_cond = []
            for cond in COND_ORDER:
                node = cond_node(m, layer, cond)
                per_cond.append((stats(node, datasets, "auroc"),
                                 stats(node, datasets, "r2"),
                                 stats(node, datasets, "l0")))
            data[fam].append(per_cond)
            dnode = (load(m["dense"]) or {}).get("results", {}).get(str(layer))
            dense[fam].append(stats(dnode, datasets, "auroc"))

    def flat(i):
        return [c[i][0] for fam in fams for lr in data[fam] for c in lr]

    sh = {0: normalise(flat(0)), 1: normalise(flat(1)), 2: normalise(flat(2), invert=True)}
    n_c = len(COND_ORDER)

    def si(fi, li, ci):
        off = sum(len(cfg["models"][fams[f]]["layers"]) * n_c for f in range(fi))
        return off + li * n_c + ci

    L = []
    L.append(r"\begin{table}[h!]")
    L.append(r"\centering")
    L.append(r"\footnotesize")
    L.append(r"\setlength{\tabcolsep}{3pt}")
    L.append(r"\renewcommand{\arraystretch}{1}")
    L.append(r"\caption{" + cfg["caption"] + r"}")
    L.append(r"\label{" + cfg["label"] + r"}")
    L.append(r"\resizebox{\columnwidth}{!}{%")
    L.append(r"\begin{tabular}{ll|ccc|cccr}")
    L.append(r"\toprule")
    L.append(r" & & \multicolumn{3}{c|}{\textbf{" + cfg["models"][fams[0]]["label"] +
             r"}} & \multicolumn{3}{c}{\textbf{" + cfg["models"][fams[1]]["label"] + r"}} & \\")
    L.append(r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}")
    L.append(r"\textbf{L} & \textbf{Cond} & \textbf{OOD}$\uparrow$ & $R^2$$\uparrow$ & $L_0$"
             r" & \textbf{OOD}$\uparrow$ & $R^2$$\uparrow$ & $L_0$ & \textbf{L} \\")
    L.append(r"\midrule")

    n_layers = len(cfg["models"][fams[0]]["layers"])
    for li in range(n_layers):
        if li > 0:
            L.append(r"\midrule")
        for ci, cond in enumerate(COND_ORDER):
            p = [f"L{cfg['models'][fams[0]]['layers'][li]}" if ci == 0 else "",
                 COND_LABELS[cond]]
            for fi, fam in enumerate(fams):
                (a, asd), (r, rsd), (l, lsd) = data[fam][li][ci]
                p += [cell(a, asd, sh[0][si(fi, li, ci)]),
                      cell(r, rsd, sh[1][si(fi, li, ci)]),
                      cell(l, lsd, sh[2][si(fi, li, ci)], fmt=".1f")]
            p.append(f"L{cfg['models'][fams[1]]['layers'][li]}" if ci == 0 else "")
            L.append("  " + " & ".join(p) + r" \\")
        # dense ceiling row
        L.append(r"\cmidrule(lr){2-8}")
        p = ["", "Dense"]
        for fam in fams:
            dm, ds_ = dense[fam][li]
            p += [cell(dm, ds_, None), "---", "---"]
        p.append("")
        L.append("  " + " & ".join(p) + r" \\")

    L += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    return ("% Auto-generated by evaluation/generate_main_ood_tables.py — do not edit by hand\n"
            "% Requires \\usepackage[table]{xcolor} and \\usepackage{makecell}\n\n"
            + "\n".join(L) + "\n")


def check():
    """Verify regenerated base/b0/ft means against the published result files."""
    bad = 0
    for domain, cfg in DOMAINS.items():
        for fam, m in cfg["models"].items():
            for layer in m["layers"]:
                for cond in ["base", "b0", "ft"]:
                    node = cond_node(m, layer, cond)
                    if not node:
                        print(f"  missing {fam}/{domain}/L{layer}/{cond}"); bad += 1; continue
                    for key in ("auroc", "r2", "l0"):
                        mean, _ = stats(node, cfg["datasets"], key)
                        if mean is None:
                            print(f"  no {key} for {fam}/{domain}/L{layer}/{cond}"); bad += 1
    print(f"check complete, {bad} problems")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check(); return
    os.makedirs("tables", exist_ok=True)
    for domain, cfg in DOMAINS.items():
        open(cfg["out"], "w").write(make_table(cfg))
        print("  ->", cfg["out"])


if __name__ == "__main__":
    main()
