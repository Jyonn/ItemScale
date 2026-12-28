"""Paired replications of the unmodified four-layer MIND REC baselines."""

import argparse
import json
from pathlib import Path

import torch

from arrival import BASE
from multitask import setup
from run import evaluate, fit, read_data

SEEDS = (2026, 2027, 2028, 2029, 2030)
MODELS = ("item", "atomic-rec")


def replicate(name, seed, train, test, limits):
    dst = BASE / "mind" / str(seed) / name
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "done.json").is_file():
        print("Already finished", dst)
        return
    args, source, fresh = setup("mind", name, limits)
    args.seed = seed
    args.out = str(BASE)
    model = fresh()
    rows = []
    for p in [1, 2, 3]:
        epochs, lr, rng = (
            (args.epochs, args.lr, seed)
            if p == 1
            else (args.ft_epochs, args.ft_lr, seed + p)
        )
        stats = fit(model, train[p - 1], limits[p - 1], epochs, lr, args.batch, rng)
        torch.save(model.state_dict(), dst / f"p{p}.pt")
        scores = evaluate(
            model, test[p], limits[p - 1], limits[p], args.batch, dst / f"p{p}.npy"
        )
        rows.append({"period": p, "train": stats, **scores})
        print(seed, name, p, scores["all"]["ndcg10"], flush=True)
    (dst / "done.json").write_text(
        json.dumps(
            {"name": name, "config": vars(args), "quantizer": source, "periods": rows},
            indent=2,
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int, choices=SEEDS[1:])
    ap.add_argument(
        "--models", nargs="+", choices=(*MODELS, "rq4plus1"), default=MODELS
    )
    opts = ap.parse_args()
    data = read_data(Path("cache/mind"), torch.device("cuda"))
    for arm in opts.models:
        replicate(arm, opts.seed, *data)
    print("COMPLETE")
