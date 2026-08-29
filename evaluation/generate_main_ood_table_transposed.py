"""
Transposed variant of the main OOD table: layers on the rows, condition x metric
on the columns.

The variant currently in the paper puts metric x condition on the rows and the
layers on the columns. This one is its transpose:

    rows    : domain -> model family -> layer
    columns : condition (Base / beta=0 / ProbeSAE / G-SAE) x metric (AUROC, R^2, L0),
              plus the dense-probe ceiling

It is shorter in rows (22 against 28) but much wider (14 columns against 10),
so inside \\resizebox the type is scaled down further. Generated so the two can
be compared directly; only one should be active in the paper at a time.

Usage:
    python -m evaluation.generate_main_ood_table_transposed
"""

import os

from evaluation.generate_main_ood_tables import DOMAINS, load, stats, cond_node

GRAD_CAP = 70
COND_ORDER = ["base", "b0", "ft", "gsae"]
COND_LABELS = {"base": "Base", "b0": r"$\beta\!=\!0$",
               "ft": r"\name", "gsae": "G-SAE"}
METRICS = [("auroc", r"OOD$\uparrow$", ".3f", False),
           ("r2", r"$R^2\uparrow$", ".3f", False),
           ("l0", r"$L_0$", ".1f", True)]
DOMAIN_TITLE = {"toxicity": "Toxicity", "sentiment": "Sentiment"}
OUT = "tables/main_ood_transposed.tex"

CAPTION = (r"\textbf{OOD Results.} Mean OOD AUROC, reconstruction fidelity ($R^2$) and sparsity "
           r"($L_0$) per layer, over HateCheck EN/ES/IT/FR $+$ MeasuringHate for toxicity and "
           r"Amazon Reviews EN/DE/ES/FR/JA for sentiment. \emph{Dense} is the dense-probe AUROC, "
           r"i.e.\ the concept faithfulness ceiling. Colour is scaled within each "
           r"(domain, metric) block; darker is better, and sparser for $L_0$. Standard deviation "
           r"over the OOD sets in parentheses; per-dataset breakdowns in Appendix~\ref{app:quantitative}.")


def scale(values, invert=False):
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    lo, hi = min(clean), max(clean)
    if hi - lo < 1e-4:
        return None
    # sequential shading: bounds are given worst-then-best, which is what
    # encodes the direction for metrics where lower is better
    return (hi, lo) if invert else (lo, hi)


SHOW_STD = os.environ.get("OOD_TABLE_STD", "1") == "1"   # std shown by default


def cell(mean, sc, fmt, sd=None):
    if mean is None:
        return "---"
    body = f"{mean:{fmt}}"
    if SHOW_STD and sd is not None:
        body += r"\,{\tiny(" + f"{sd:{fmt}}" + r")}"
    if sc is None:
        return body
    worst, best = sc
    return (r"\gradientcell{%.4f}{%.4f}{%.4f}{softpurple}{%d}"
            % (mean, worst, best, GRAD_CAP)) + body


def main():
    os.makedirs("tables", exist_ok=True)
    ncol = 1 + len(COND_ORDER) * len(METRICS) + 1     # layer + 4x3 + dense

    L = [r"\begin{table*}[t]", r"\centering", r"\footnotesize",
         r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{0.95}",
         r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{@{}l" + "|ccc" * len(COND_ORDER) + r"|c@{}}", r"\toprule"]
    L.append(r"\textbf{Layer} & " +
             " & ".join(r"\multicolumn{3}{c|}{\textbf{%s}}" % COND_LABELS[c] for c in COND_ORDER) +
             r" & \emph{Dense} \\")
    L.append(r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}\cmidrule(lr){14-14}")
    L.append(r" & " + " & ".join(m[1] for _ in COND_ORDER for m in METRICS) + r" & OOD$\uparrow$ \\")
    L.append(r"\midrule")

    for di, (domain, cfg) in enumerate(DOMAINS.items()):
        if di:
            L.append(r"\midrule")
        datasets = cfg["datasets"]
        # colour scales are per (domain, metric), as in the other variant
        scales = {}
        for key, _, _, invert in METRICS:
            vals = []
            for fam, m in cfg["models"].items():
                for layer in m["layers"]:
                    for cond in COND_ORDER:
                        vals.append(stats(cond_node(m, layer, cond), datasets, key)[0])
            scales[key] = scale(vals, invert=invert)

        for fi, (fam, m) in enumerate(cfg["models"].items()):
            head = DOMAIN_TITLE[domain] + (r"\quad\textbar\quad " if False else " --- ") + m["label"]
            L.append(r"\multicolumn{%d}{@{}l}{\textbf{%s}} \\" % (ncol, head))
            for layer in m["layers"]:
                row = [r"\quad L%d" % layer]
                for cond in COND_ORDER:
                    node = cond_node(m, layer, cond)
                    for key, _, fmt, _ in METRICS:
                        mv, sv = stats(node, datasets, key)
                        row.append(cell(mv, scales[key], fmt, sv))
                dnode = (load(m["dense"]) or {}).get("results", {}).get(str(layer))
                dm, dsd = stats(dnode, datasets, "auroc")
                row.append(cell(dm, None, ".3f", dsd))
                L.append("  " + " & ".join(row) + r" \\")

    L += [r"\bottomrule", r"\end{tabular}%", r"}",
          r"\caption{" + CAPTION + r"}", r"\label{tab:results_ood}", r"\end{table*}"]
    open(OUT, "w").write("% Auto-generated by evaluation/generate_main_ood_table_transposed.py\n\n"
                         + "\n".join(L) + "\n")
    print("  ->", OUT, "| columns:", ncol)


if __name__ == "__main__":
    main()
