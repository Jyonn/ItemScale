"""Parallel 4+1 trained by token CE to separate the change of loss from decoding."""

import argparse
import json
from pathlib import Path

import torch

from ar_train import ROOT
from multitask import setup
from run import evaluate, fit, read_data


def train_control(ds):
    dst = ROOT / ds / "parallel-token"
    if (dst / "trained.json").exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    train, test, limits = read_data(Path("cache") / ds, torch.device("cuda"))
    opts, source, fresh = setup(ds, "rq4plus1", limits)
    model = fresh()
    opts.objective = model.objective = "token"
    opts.out = str(ROOT)
    assert model.alpha == 0
    results = []
    for p in (1, 2, 3):
        stats = fit(
            model,
            train[p - 1],
            limits[p - 1],
            opts.epochs if p == 1 else opts.ft_epochs,
            opts.lr if p == 1 else opts.ft_lr,
            opts.batch,
            opts.seed if p == 1 else opts.seed + p,
        )
        torch.save(model.state_dict(), dst / f"p{p}.pt")
        result = evaluate(
            model, test[p], limits[p - 1], limits[p], opts.batch, dst / f"p{p}.npy"
        )
        results.append({"train": stats, **result})
        print(ds, p, result["all"], flush=True)
    (dst / "trained.json").write_text(
        json.dumps(
            {"config": vars(opts), "source": source, "stages": results}, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["mind", "beauty"])
    args = ap.parse_args()
    train_control(args.dataset)
    print("COMPLETE")
