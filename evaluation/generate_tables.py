"""
Generate LaTeX tables from evaluation JSON results.

Produces one .tex file per (model, domain, eval_type):
  tables/{domain}_{model}_id.tex
  tables/{domain}_{model}_ood.tex
  tables/{domain}_{model}_causal.tex

ID table    : Layer × Condition rows, columns = AUROC | R² | L0 | MSE
OOD table   : Layer × Condition × Dataset rows, columns = AUROC | R² | L0
Causal table: one subtable per layer;
              rows = Condition × Dataset, columns = BL | k=1..50

Usage:
    python -m evaluation.generate_tables
    python -m evaluation.generate_tables --domain toxicity --model gemma
"""
import argparse
import json
import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

RESULT_FILES = {
    ("toxicity", "gemma"): {
        "id":     "results/toxicity/gemma_id.json",
        "ood":    "results/toxicity/gemma_ood.json",
        "causal": "results/toxicity/gemma_causal.json",
    },
    ("toxicity", "llama"): {
        "id":     "results/toxicity/llama_id.json",
        "ood":    "results/toxicity/llama_ood.json",
        "causal": "results/toxicity/llama_causal.json",
    },
    ("sentiment", "gemma"): {
        "id":     "results/sentiment/gemma_sentiment_id.json",
        "ood":    "results/sentiment/gemma_sentiment_ood.json",
        "causal": "results/sentiment/gemma_sentiment_causal.json",
    },
    ("sentiment", "llama"): {
        "id":     "results/sentiment/llama_sentiment_id.json",
        "ood":    "results/sentiment/llama_sentiment_ood.json",
        "causal": "results/sentiment/llama_sentiment_causal.json",
    },
}

OOD_DISPLAY = {
    "hatecheck_en":  "HC-en",
    "hatecheck_es":  "HC-es",
    "hatecheck_it":  "HC-it",
    "hatecheck_fr":  "HC-fr",
    "measuring_hate": "MH",
    "amazon_en":     "Amz-en",
    "amazon_de":     "Amz-de",
    "amazon_es":     "Amz-es",
    "amazon_fr":     "Amz-fr",
    "amazon_ja":     "Amz-ja",
}

CONDITIONS   = ["base", "b0", "ft"]
COND_DISPLAY = {"base": "base", "b0": r"$\beta$=0", "ft": "ProbeSAE"}
K_VALUES     = [1, 2, 3, 5, 10, 20, 30, 50]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fmt(v, dec=4):
    if v is None:
        return "—"
    return f"{v:.{dec}f}"


def bold(s):
    return r"\textbf{" + s + "}"


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def best_in_group(rows, metric_idx):
    """Return index (in rows) of best value for a given column index."""
    vals = []
    for r in rows:
        try:
            vals.append(float(r[metric_idx]))
        except (TypeError, ValueError):
            vals.append(None)
    valid = [v for v in vals if v is not None]
    if not valid:
        return None
    best_val = max(valid)  # higher is better for AUROC, R²; for MSE would be min
    return vals.index(best_val)


# ---------------------------------------------------------------------------
# ID table
# ---------------------------------------------------------------------------

def make_id_table(data: dict, domain: str, model: str) -> str:
    results = data["results"]
    layers  = sorted(results.keys(), key=int)

    lines = []
    lines.append(r"\begin{tabular}{llcccc}")
    lines.append(r"\toprule")
    lines.append(r"Layer & Condition & AUROC & R$^2$ & L0 & MSE \\")
    lines.append(r"\midrule")

    for layer in layers:
        conds = results[layer]
        # collect rows for bolding
        row_data = []
        for cond in CONDITIONS:
            if cond not in conds:
                continue
            m = conds[cond]
            row_data.append((cond, m.get("auroc"), m.get("r2"), m.get("l0"), m.get("mse")))

        # best AUROC and R² per layer group
        auroc_vals = [r[1] for r in row_data]
        r2_vals    = [r[2] for r in row_data]
        best_auroc = max((v for v in auroc_vals if v is not None), default=None)
        best_r2    = max((v for v in r2_vals    if v is not None), default=None)

        for i, (cond, auroc, r2, l0, mse) in enumerate(row_data):
            layer_cell = f"L{layer}" if i == 0 else ""

            a_s  = fmt(auroc)
            r2_s = fmt(r2)
            l0_s = fmt(l0, 1)
            m_s  = fmt(mse, 5)

            if auroc is not None and best_auroc is not None and abs(auroc - best_auroc) < 1e-9:
                a_s = bold(a_s)
            if r2 is not None and best_r2 is not None and abs(r2 - best_r2) < 1e-9:
                r2_s = bold(r2_s)

            lines.append(
                f"  {layer_cell} & {COND_DISPLAY[cond]} & {a_s} & {r2_s} & {l0_s} & {m_s} \\\\"
            )

        lines.append(r"\midrule")

    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# OOD table
# ---------------------------------------------------------------------------

def make_ood_table(data: dict, domain: str, model: str) -> str:
    results = data["results"]
    layers  = sorted(results.keys(), key=int)

    # Determine dataset order from first available layer/cond
    ds_order = []
    for layer in layers:
        for cond in CONDITIONS:
            if cond in results[layer] and results[layer][cond]:
                ds_order = list(results[layer][cond].keys())
                break
        if ds_order:
            break

    lines = []
    lines.append(r"\begin{tabular}{lllccc}")
    lines.append(r"\toprule")
    lines.append(r"Layer & Condition & Dataset & AUROC & R$^2$ & L0 \\")
    lines.append(r"\midrule")

    for layer in layers:
        conds = results[layer]
        first_layer = True

        for cond in CONDITIONS:
            if cond not in conds or not conds[cond]:
                continue
            ds_dict = conds[cond]
            first_cond = True

            for ds_key in ds_order:
                if ds_key not in ds_dict:
                    continue
                m = ds_dict[ds_key]

                layer_cell = f"L{layer}" if first_layer else ""
                cond_cell  = COND_DISPLAY[cond] if first_cond else ""
                ds_cell    = OOD_DISPLAY.get(ds_key, ds_key)

                lines.append(
                    f"  {layer_cell} & {cond_cell} & {ds_cell} & "
                    f"{fmt(m.get('auroc'))} & {fmt(m.get('r2'))} & {fmt(m.get('l0'), 1)} \\\\"
                )
                first_layer = False
                first_cond  = False

        lines.append(r"\midrule")

    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Causal table  (one subtable per layer)
# ---------------------------------------------------------------------------

def make_causal_table(data: dict, domain: str, model: str) -> str:
    """
    One subtable per layer.
    Each (condition, dataset) gets two rows:
      - AUROC drop  at k = 1..50  (positive = ablation hurts prediction)
      - Flip rate   at k = 1..50  (fraction of samples that change prediction)
    Baseline AUROC shown in the BL column of the first row only.
    """
    results = data["results"]
    layers  = sorted(results.keys(), key=int)

    # Determine dataset order
    ds_order = []
    for layer in layers:
        for cond in CONDITIONS:
            cell = results[layer].get(cond)
            if cell and cell.get("datasets"):
                ds_order = list(cell["datasets"].keys())
                break
        if ds_order:
            break

    k_header = " & ".join([f"k={k}" for k in K_VALUES])

    all_blocks = []

    for layer in layers:
        # col: Condition | Dataset | Metric | BL | k=1 .. k=50
        col_spec = f"lllc{'c' * len(K_VALUES)}"
        block = []
        block.append(f"% --- Layer {layer} ---")
        block.append(r"\begin{tabular}{" + col_spec + r"}")
        block.append(r"\toprule")
        block.append(
            f"Condition & Dataset & Metric & BL & {k_header} \\\\"
        )
        block.append(r"\midrule")

        for cond in CONDITIONS:
            cell = results[layer].get(cond)
            if cell is None:
                continue
            datasets = cell.get("datasets", {})
            first_cond = True

            for ds_key in ds_order:
                ds = datasets.get(ds_key)
                if ds is None:
                    continue

                cond_cell = COND_DISPLAY[cond] if first_cond else ""
                ds_cell   = OOD_DISPLAY.get(ds_key, ds_key)
                baseline  = ds.get("baseline", {}).get("auroc")
                bl_s      = fmt(baseline)

                abl = ds.get("ablation_results", {})

                # Row 1: AUROC drop
                drop_vals = []
                for k in K_VALUES:
                    v = abl.get(str(k), {}).get("auroc_drop")
                    drop_vals.append(fmt(v) if v is None else f"{v:+.4f}")

                block.append(
                    f"  {cond_cell} & {ds_cell} & AUROC drop & {bl_s} & "
                    + " & ".join(drop_vals) + r" \\"
                )

                # Row 2: flip rate (no BL value — use em-dash)
                flip_vals = []
                for k in K_VALUES:
                    v = abl.get(str(k), {}).get("flip_rate")
                    flip_vals.append(fmt(v) if v is None else f"{v:.4f}")

                block.append(
                    f"  & & Flip rate & — & "
                    + " & ".join(flip_vals) + r" \\"
                )

                first_cond = False

            block.append(r"\midrule")

        block[-1] = r"\bottomrule"
        block.append(r"\end{tabular}")
        all_blocks.append("\n".join(block))

    return "\n\n".join(all_blocks)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def make_header(domain, model, eval_type):
    return (
        f"% Auto-generated — {model.upper()} {domain} {eval_type.upper()}\n"
        f"% Do not edit by hand — rerun evaluation/generate_tables.py\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=["toxicity", "sentiment"], default=None)
    parser.add_argument("--model",  choices=["gemma", "llama"],        default=None)
    args = parser.parse_args()

    os.makedirs("tables", exist_ok=True)

    keys = list(RESULT_FILES.keys())
    if args.domain:
        keys = [k for k in keys if k[0] == args.domain]
    if args.model:
        keys = [k for k in keys if k[1] == args.model]

    for (domain, model) in keys:
        paths = RESULT_FILES[(domain, model)]

        for eval_type, path in paths.items():
            d = load(path)
            if d is None:
                print(f"  MISSING: {path}")
                continue

            if eval_type == "id":
                body = make_id_table(d, domain, model)
            elif eval_type == "ood":
                body = make_ood_table(d, domain, model)
            else:
                body = make_causal_table(d, domain, model)

            out_path = f"tables/{domain}_{model}_{eval_type}.tex"
            with open(out_path, "w") as f:
                f.write(make_header(domain, model, eval_type))
                f.write("\n")
                f.write(body)
                f.write("\n")

            print(f"  → {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
