"""Export aggregate results only. Pair tests by user with event weighting."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def paired(ft, refit, user):
    def ndcg(x):
        return (x <= 10) / np.log2(1 + x)

    diff = ndcg(ft) - ndcg(refit)
    effect = diff.mean()
    _, cluster = np.unique(user, return_inverse=True)
    influence = np.bincount(cluster, weights=diff - effect)
    n = len(influence)
    se = np.sqrt((influence**2).sum() * n / (n - 1)) / len(diff)
    return [
        round(float(x * 100), 5)
        for x in (effect, effect - 1.96 * se, effect + 1.96 * se)
    ]


def summarize(dataset, args):
    root = Path("cache") / dataset
    out = Path(args.out) / dataset / str(args.seed)
    rows, contrasts = [], []
    meta = json.loads((root / "meta.json").read_text())
    for p in range(1, 4):
        user = np.loadtxt(
            root / f"{p}.tsv", dtype=np.int64, usecols=[meta["window"] + 2]
        )
        for model in args.models:
            run = out / model
            for strategy in ["base"] if p == 1 else ["frozen", "ft", "retrain"]:
                r = json.loads((run / f"p{p}-{strategy}.json").read_text())
                t = r["train"] or {}
                assert r["all"]["n"] == len(user)
                rows.append(
                    dict(
                        dataset=dataset,
                        model=model,
                        period=p,
                        strategy=strategy,
                        seed=args.seed,
                        width=r["config"]["width"],
                        parameters=r["parameters"],
                        seconds=round(t.get("seconds", 0), 3),
                        steps=t.get("steps", 0),
                        train_targets=t.get("targets", 0),
                        **{
                            f"{g}_{k}": v
                            for g in ("all", "new", "old")
                            for k, v in r[g].items()
                        },
                    )
                )
            if p > 1:
                ft = np.load(run / f"p{p}-ft.npy")
                for control in ["frozen", "retrain"]:
                    diff, lo, hi = paired(
                        ft, np.load(run / f"p{p}-{control}.npy"), user
                    )
                    contrasts.append(
                        {
                            "dataset": dataset,
                            "model": model,
                            "period": p,
                            "control": control,
                            "ft_minus_control_pp": diff,
                            "lower95": lo,
                            "upper95": hi,
                        }
                    )
    dst = Path("results") / str(args.seed)
    dst.mkdir(exist_ok=True, parents=True)
    for suffix, entries in [("metrics", rows), ("paired", contrasts)]:
        with (dst / f"{dataset}-{suffix}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(entries[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(entries)
    meta["coding"] = {
        m: json.loads((root / f"{m}.json").read_text())
        for m in args.models
        if m != "atomic"
    }
    (dst / f"{dataset}.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="+", choices=["mind", "beauty"])
    ap.add_argument("--models", nargs="+", default=["pq", "rq", "atomic"])
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    for dataset in args.dataset:
        summarize(dataset, args)
