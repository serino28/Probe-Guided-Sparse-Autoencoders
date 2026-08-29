"""
Merge the causal-intervention results of all four conditions into one file per
(family, domain), so the main causal table can treat G-SAE like any other SAE.

The ablation results live in per-layer files (one per condition), which is the
only place where all four conditions are present in the same format:

    results/toxicity/{family}_causal/{family}_L{n}_{cond}_causal.json
    results/sentiment/{family}_sentiment_causal/{family}_L{n}_{cond}_sentiment_causal.json

The steering results live in two aggregate files, one for base/b0/ft and one for
G-SAE (produced by a later run):

    results/{domain}/{family}_steering_probe.json
    results/{domain}/gsae_steering/{family}_steering_probe.json

Outputs, both in the aggregate layout {"results": {layer: {cond: {"datasets": ...}}}}:

    results/{domain}/{family}_causal_all.json
    results/{domain}/{family}_steering_all.json

Usage:
    python -m evaluation.merge_gsae_causal
"""

import json
import os

CELLS = {
    ("toxicity", "gemma"): ([13, 16, 24, 25], "results/toxicity/gemma_causal",
                            "gemma_L{L}_{c}_causal.json"),
    ("toxicity", "llama"): ([16, 17, 18, 19], "results/toxicity/llama_causal",
                            "llama_L{L}_{c}_causal.json"),
    ("sentiment", "gemma"): ([22, 23, 24, 25], "results/sentiment/gemma_sentiment_causal",
                             "gemma_L{L}_{c}_sentiment_causal.json"),
    ("sentiment", "llama"): ([16, 17, 18, 19], "results/sentiment/llama_sentiment_causal",
                             "llama_L{L}_{c}_sentiment_causal.json"),
}
CONDS = ["base", "b0", "ft", "gsae"]


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    for (domain, family), (layers, ddir, pattern) in CELLS.items():
        # ---- ablation, from the per-layer files ----
        abl = {"metadata": {"family": family, "domain": domain,
                            "source": f"{ddir}/{pattern}"},
               "results": {}}
        missing = []
        for L in layers:
            per_cond = {}
            for c in CONDS:
                path = os.path.join(ddir, pattern.format(L=L, c=c))
                d = jload(path)
                if d is None:
                    missing.append(os.path.basename(path)); continue
                per_cond[c] = {"datasets": d["datasets"]}
            abl["results"][str(L)] = per_cond
        out = f"results/{domain}/{family}_causal_all.json"
        json.dump(abl, open(out, "w"))
        print(f"wrote {out}  layers={len(abl['results'])} "
              f"conds/layer={sorted(set(len(v) for v in abl['results'].values()))}"
              + (f"  MISSING: {missing}" if missing else ""))

        # ---- steering, merging the two aggregate files ----
        base = jload(f"results/{domain}/{family}_steering_probe.json") or {"results": {}}
        gs = jload(f"results/{domain}/gsae_steering/{family}_steering_probe.json") or {"results": {}}
        st = {"metadata": {"family": family, "domain": domain,
                           "source": "steering_probe.json + gsae_steering/steering_probe.json"},
              "results": {}}
        for L in layers:
            merged = dict(base["results"].get(str(L), {}))
            merged.update(gs["results"].get(str(L), {}))
            st["results"][str(L)] = merged
        out = f"results/{domain}/{family}_steering_all.json"
        json.dump(st, open(out, "w"))
        print(f"wrote {out}  conds/layer="
              f"{sorted(set(len(v) for v in st['results'].values()))}")


if __name__ == "__main__":
    main()
