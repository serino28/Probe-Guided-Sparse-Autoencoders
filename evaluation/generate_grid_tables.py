"""
Generate LaTeX grid-search tables for the appendix.

One table per layer; rows sorted chronologically (beta asc, N asc, E asc);
selected config in bold.  Caption shows base SAE metrics.

Grids available:
  LLaMA  toxicity : results/toxicity/grid_llama_topk.json
  Gemma  sentiment: results/sentiment/grid_gemma_sentiment.json
  LLaMA  sentiment: results/sentiment/grid_llama_sentiment.json

(Gemma toxicity has no grid — fixed configs from prior work.)

Outputs:
  tables/grid_llama_toxicity.tex
  tables/grid_gemma_sentiment.tex
  tables/grid_llama_sentiment.tex

Usage:
    python -m evaluation.generate_grid_tables
"""
import json
import os

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

GRIDS = {
    ("llama", "toxicity"): {
        "grid":     "results/toxicity/grid_llama_topk.json",
        "base":     "results/toxicity/base_metrics_llama.json",
        "selected": "results/toxicity/selected_configs_llama.json",
        "out":      "tables/grid_llama_toxicity.tex",
    },
    ("gemma", "sentiment"): {
        "grid":     "results/sentiment/grid_gemma_sentiment.json",
        "base":     "results/sentiment/base_metrics_gemma.json",
        "selected": "results/sentiment/selected_configs_gemma.json",
        "out":      "tables/grid_gemma_sentiment.tex",
    },
    ("llama", "sentiment"): {
        "grid":     "results/sentiment/grid_llama_sentiment.json",
        "base":     "results/sentiment/base_metrics_llama.json",
        "selected": "results/sentiment/selected_configs_llama_sentiment.json",
        "out":      "tables/grid_llama_sentiment.tex",
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load(path):
    with open(path) as f:
        return json.load(f)


def fmt(v, dec=4):
    if v is None:
        return "—"
    return f"{v:.{dec}f}"


def fmtn(v, dec=0):
    """Format integer-like (epochs, beta)."""
    if v is None:
        return "—"
    if isinstance(v, float) and v == int(v):
        return str(int(v))
    return str(v)


def fmt_n(v):
    """Format train_samples as '60k', '80k', '100k', etc."""
    if v is None:
        return "—"
    n = int(v)
    if n % 1000 == 0:
        return f"{n // 1000}k"
    return str(n)


def bold(s):
    return r"\textbf{" + s + r"}"


def is_selected(run, sel_cfg):
    """Check if a run matches the selected config (beta, N, E)."""
    return (
        float(run.get("beta_class", -1)) == float(sel_cfg.get("beta_class", -99))
        and int(run.get("train_samples", -1)) == int(sel_cfg.get("train_samples", -99))
        and int(run.get("epochs", -1))        == int(sel_cfg.get("epochs", -99))
    )


def normalise_grid(raw):
    """
    Return {layer_str: [run_dicts]}, handling both grid formats:
      - {"runs": [...], "metadata": ...}   (LLaMA toxicity)
      - {"22": [...], "23": [...], ...}    (sentiment grids)
    """
    if "runs" in raw:
        grid = {}
        for r in raw["runs"]:
            lk = str(r["layer"])
            grid.setdefault(lk, []).append(r)
        return grid
    return {k: v for k, v in raw.items() if k.lstrip("-").isdigit()}


# ---------------------------------------------------------------------------
# Table builder
# ---------------------------------------------------------------------------

def make_grid_tex(model, domain, grid_raw, base_metrics, selected):
    grid   = normalise_grid(grid_raw)
    layers = sorted(grid.keys(), key=int)
    model_label = "Gemma" if model == "gemma" else "LLaMA"

    tables = []

    for layer in layers:
        runs = [r for r in grid[layer]
                if r.get("status") == "success"
                and int(r.get("train_samples", 0)) >= 60000]
        # Chronological order: beta asc, N asc, E asc
        runs.sort(key=lambda r: (
            float(r.get("beta_class", 0)),
            int(r.get("train_samples", 0)),
            int(r.get("epochs", 0)),
        ))

        bm       = base_metrics.get(layer, {})
        l0_base  = bm.get("l0_base")
        r2_base  = bm.get("r2_base")
        auroc_b  = bm.get("auroc_base_sparse")   # base SAE AUROC
        auroc_d  = bm.get("auroc_dense")          # dense probe AUROC
        sel_cfg  = selected.get(layer, {})

        # Build caption with base metrics
        cap_parts = []
        if l0_base  is not None: cap_parts.append(f"$L_0$={l0_base:.1f}")
        if r2_base  is not None: cap_parts.append(f"$R^2$={r2_base:.4f}")
        if auroc_b  is not None: cap_parts.append(f"AUROC$_b$={auroc_b:.4f}")
        if auroc_d  is not None: cap_parts.append(f"AUROC$_d$={auroc_d:.4f}")
        caption = f"{model_label} Layer {layer}. Base: {', '.join(cap_parts)}"
        label   = f"tab:{model}_layer{layer}"

        block = []
        block.append(r"\begin{table}[h]")
        block.append(r"\centering")
        block.append(r"\footnotesize")
        block.append(f"\\caption{{{caption}}}")
        block.append(r"\begin{tabular}{ccc|ccc}")
        block.append(r"\toprule")
        block.append(r"$\beta_c$ & $N$ & $E$ & $L_0$ & $R^2$ & AUROC$_{ft}$ \\")
        block.append(r"\midrule")

        for run in runs:
            beta  = run.get("beta_class")
            n     = run.get("train_samples")
            e     = run.get("epochs")
            auroc = run.get("auroc")
            r2    = run.get("r2")
            l0    = run.get("l0")

            sel = is_selected(run, sel_cfg)

            beta_s  = fmtn(beta)
            n_s     = fmt_n(n)
            e_s     = fmtn(e)
            l0_s    = fmt(l0, 1)
            r2_s    = fmt(r2)
            auroc_s = fmt(auroc)

            if sel:
                beta_s  = bold(beta_s)
                n_s     = bold(n_s)
                e_s     = bold(e_s)
                l0_s    = bold(l0_s)
                r2_s    = bold(r2_s)
                auroc_s = bold(auroc_s)

            block.append(
                f"  {beta_s} & {n_s} & {e_s} & {l0_s} & {r2_s} & {auroc_s} \\\\"
            )

        block.append(r"\bottomrule")
        block.append(r"\end{tabular}")
        block.append(f"\\label{{{label}}}")
        block.append(r"\end{table}")
        tables.append("\n".join(block))

    header = (
        f"% Auto-generated — {model.upper()} {domain} grid search\n"
        f"% Rows ordered chronologically (beta asc, N asc, E asc).\n"
        f"% Selected config shown in bold.\n"
        f"% Do not edit by hand — rerun evaluation/generate_grid_tables.py\n\n"
    )
    return header + "\n\n".join(tables) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs("tables", exist_ok=True)

    for (model, domain), cfg in GRIDS.items():
        missing = [p for p in [cfg["grid"], cfg["base"], cfg["selected"]]
                   if not os.path.exists(p)]
        if missing:
            print(f"  SKIP {model} {domain} — missing: {missing}")
            continue

        grid_raw  = load(cfg["grid"])
        base      = load(cfg["base"])
        selected  = load(cfg["selected"])

        tex = make_grid_tex(model, domain, grid_raw, base, selected)

        with open(cfg["out"], "w") as f:
            f.write(tex)
        print(f"  → {cfg['out']}")

    print("Done.")


if __name__ == "__main__":
    main()
