"""
Assemble the G-SAE condition into the same schema as `results/{domain}/{family}_ood.json`.

G-SAE was added to the evaluation after the original OOD sweep, so its numbers
live in two places:

  * OOD AUROC per dataset   -> results/{domain}/{family}_linear_probes.json
                               (the "lr" probe, which reproduces the published
                                AUROC values to four decimals)
  * R^2 / L0 / MSE per dataset -> results/{domain}/{family}_recon_metrics.json
                               (evaluation/run_recon_metrics.py)

This script joins them into results/{domain}/{family}_ood_gsae.json with the
layout {"results": {layer: {"gsae": {dataset: {auroc, r2, l0, mse}}}}}, so the
table generators can treat G-SAE exactly like base / b0 / ft.

Usage:
    python -m evaluation.merge_gsae_ood
"""

import json
import os

CELLS = [("toxicity", "gemma"), ("toxicity", "llama"),
         ("sentiment", "gemma"), ("sentiment", "llama")]
CONDS = ["gsae"]


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    for domain, family in CELLS:
        lp = jload(f"results/{domain}/{family}_linear_probes.json")
        rc = jload(f"results/{domain}/{family}_recon_metrics.json")
        if lp is None or rc is None:
            print(f"skip {family}/{domain}: missing inputs")
            continue

        out = {"metadata": {"family": family, "domain": domain,
                            "source_auroc": "linear_probes.json (lr probe)",
                            "source_recon": "recon_metrics.json"},
               "results": {}}

        for layer, lres in lp["results"].items():
            per_cond = {}
            for cond in CONDS:
                c = lres.get("conditions", {}).get(cond)
                if not c:
                    continue
                auroc_pd = c.get("lr", {}).get("sparse_per_dataset", {})
                recon_pd = rc["results"].get(layer, {}).get(cond, {}).get("per_dataset", {})
                merged = {}
                for ds, auroc in auroc_pd.items():
                    m = {"auroc": auroc}
                    m.update(recon_pd.get(ds, {}))
                    merged[ds] = m
                if merged:
                    per_cond[cond] = merged
            if per_cond:
                out["results"][layer] = per_cond

        path = f"results/{domain}/{family}_ood_gsae.json"
        json.dump(out, open(path, "w"), indent=1)
        n = sum(len(v.get("gsae", {})) for v in out["results"].values())
        print(f"wrote {path}  ({len(out['results'])} layers, {n} dataset entries)")


if __name__ == "__main__":
    main()
