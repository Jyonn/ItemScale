"""Evaluate the checkpoint immediately before each incremental update."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from arrival import BASE
from dynamic import ROOT
from mind_seeds import MODELS, SEEDS
from multitask import OUT, setup
from rec_report import CONFIG
from run import evaluate


def checkpoint(ds, seed, name, p):
    if seed == CONFIG["seed"]:
        return OUT / ds / str(seed) / name / ("M.pt" if p == 2 else "M1.pt")
    return BASE / ds / str(seed) / name / f"p{p - 1}.pt"


def skip(ds, seeds):
    base = Path("cache") / ds
    meta = json.loads((base / "meta.json").read_text())
    limits = [r["items"] for r in meta["periods"]]
    tests = {
        p: torch.from_numpy(np.loadtxt(base / f"{p}.tsv", dtype=np.int64)).cuda()
        for p in (2, 3)
    }
    for name in MODELS:
        args, source, fresh = setup(ds, name, limits)
        model = fresh()
        for seed in seeds:
            for p in (2, 3):
                path = checkpoint(ds, seed, name, p)
                dst = ROOT / ds / str(seed) / name
                dst.mkdir(parents=True, exist_ok=True)
                record = dst / f"p{p}-skip.json"
                if record.exists():
                    continue
                model.load_state_dict(
                    torch.load(path, map_location="cpu", weights_only=True)
                )
                target = dst / f"p{p}-skip.npy"
                scores = evaluate(
                    model, tests[p], limits[p - 1], limits[p], args.batch, target
                )
                if p == 2 and seed == CONFIG["seed"]:
                    assert np.array_equal(
                        np.load(target), np.load(path.parent / "p2-frozen.npy")
                    )
                record.write_text(
                    json.dumps(
                        {
                            "model": name,
                            "seed": seed,
                            "period": p,
                            "checkpoint": str(path),
                            "quantizer": source,
                            "strategy": "skip",
                            "train": None,
                            **scores,
                        },
                        indent=2,
                    )
                    + "\n"
                )
                print(ds, seed, name, p, scores["all"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=("mind", "beauty"))
    ap.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    opts = ap.parse_args()
    skip(opts.dataset, opts.seeds or (SEEDS if opts.dataset == "mind" else SEEDS[:1]))
    print("COMPLETE")
