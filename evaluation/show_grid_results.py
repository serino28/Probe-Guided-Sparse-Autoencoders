"""
Print a readable grid-search summary table for manual config selection.

Usage:
    python -m evaluation.show_grid_results --domain toxicity --model llama
    python -m evaluation.show_grid_results --domain sentiment --model gemma
    python -m evaluation.show_grid_results --domain sentiment --model llama

Output saved to results/<domain>/grid_table_<model>.txt
"""
import argparse
import json
import os

GRID_PATHS = {
    ("toxicity", "llama"):   "results/toxicity/grid_llama_topk.json",
    ("sentiment", "gemma"):  "results/sentiment/grid_gemma_sentiment.json",
    ("sentiment", "llama"):  "results/sentiment/grid_llama_sentiment.json",
}
BASE_PATHS = {
    ("toxicity", "llama"):   "results/toxicity/base_metrics_llama.json",
    ("sentiment", "gemma"):  "results/sentiment/base_metrics_gemma.json",
    ("sentiment", "llama"):  "results/sentiment/base_metrics_llama.json",
}


def fmt(v, decimals=4):
    if v is None:
        return "  —   "
    return f"{v:.{decimals}f}"


def print_layer_table(layer_key, configs, base_metrics, file):
    bm = base_metrics.get(layer_key, {})
    l0_base = bm.get("l0_base")
    r2_base = bm.get("r2_base")
    auroc_base_sparse = bm.get("auroc_base_sparse")
    auroc_dense = bm.get("auroc_dense")

    header = (
        f"Layer {layer_key} | "
        f"Base: L0={l0_base:.1f}  R²={r2_base:.4f}  "
        f"AUROC_sparse={auroc_base_sparse:.4f}  AUROC_dense={auroc_dense:.4f}"
        if l0_base is not None else f"Layer {layer_key}"
    )

    ok = [c for c in configs if c.get("status") == "success"]
    ok.sort(key=lambda x: x.get("auroc", 0.0), reverse=True)

    sep = "─" * 75
    file.write(f"\n{sep}\n{header}\n{sep}\n")
    file.write(f"  {'β':>5}  {'N':>7}  {'E':>2}  {'AUROC':>7}  {'R²':>7}  {'L0':>6}  "
               f"{'ΔR²':>7}  {'ΔL0':>6}  {'R²≥base':>8}\n")
    file.write(f"  {'─'*5}  {'─'*7}  {'─'*2}  {'─'*7}  {'─'*7}  {'─'*6}  "
               f"{'─'*7}  {'─'*6}  {'─'*8}\n")

    for c in ok:
        beta = c.get("beta_class", "?")
        n    = c.get("train_samples", "?")
        e    = c.get("epochs", "?")
        auroc = c.get("auroc")
        r2   = c.get("r2")
        l0   = c.get("l0")

        dr2 = (r2 - r2_base) if (r2 is not None and r2_base is not None) else None
        dl0 = (l0 - l0_base) if (l0 is not None and l0_base is not None) else None
        r2_ok = (r2 >= r2_base) if (r2 is not None and r2_base is not None) else None

        dr2_s = (f"{dr2:+.4f}" if dr2 is not None else "   —  ")
        dl0_s = (f"{dl0:+.1f}"  if dl0 is not None else "  —  ")
        r2_ok_s = ("✓" if r2_ok else "✗") if r2_ok is not None else "?"

        file.write(
            f"  {beta:>5}  {n:>7}  {e:>2}  "
            f"{fmt(auroc)}  {fmt(r2)}  {l0:>6.1f}  "
            f"{dr2_s:>7}  {dl0_s:>6}  {r2_ok_s:>8}\n"
        )

    file.write(f"{sep}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=["toxicity", "sentiment"], required=True)
    parser.add_argument("--model",  choices=["gemma", "llama"],        required=True)
    args = parser.parse_args()

    key = (args.domain, args.model)
    grid_path = GRID_PATHS.get(key)
    base_path = BASE_PATHS.get(key)

    if not grid_path or not os.path.exists(grid_path):
        print(f"Grid file not found: {grid_path}")
        return
    if not base_path or not os.path.exists(base_path):
        print(f"Base metrics file not found: {base_path}")
        return

    with open(grid_path) as f:
        raw = json.load(f)
    with open(base_path) as f:
        base = json.load(f)

    # Normalise to {layer_str: [configs]} regardless of source format
    if "runs" in raw:
        grid = {}
        for c in raw["runs"]:
            lk = str(c["layer"])
            grid.setdefault(lk, []).append(c)
    else:
        grid = {k: v for k, v in raw.items() if k.lstrip("-").isdigit()}

    out_path = f"results/{args.domain}/grid_table_{args.model}.txt"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(out_path, "w") as f:
        title = f"Grid results — {args.model.upper()} {args.domain} (sorted by AUROC desc)"
        f.write("=" * 75 + "\n")
        f.write(title + "\n")
        f.write("=" * 75 + "\n")

        for layer_key in sorted(grid.keys(), key=int):
            print_layer_table(layer_key, grid[layer_key], base, f)

        f.write("\n")

    print(f"Table saved → {out_path}")


if __name__ == "__main__":
    main()
