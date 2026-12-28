"""Match cumulative from-scratch retraining to the existing MIND FT checkpoints."""

import argparse
import json
from pathlib import Path

import torch

from arrival import BASE
from mind_seeds import MODELS, SEEDS
from multitask import setup
from run import evaluate, fit, read_data

ROOT = Path("runs/dynamic")


def cumulative(train, limits, p):
    if p not in (2, 3):
        raise ValueError("Only P2 and P3 have an update comparison")
    data = torch.cat(train[:p])
    limit = limits[p - 1]
    assert int(data.max()) < limit
    return data, limit


def retrain(name, seed, p, data, limit, test, limits):
    dst = ROOT / "mind" / str(seed) / name
    dst.mkdir(parents=True, exist_ok=True)
    key = f"p{p}-retrain"
    record = dst / f"{key}.json"
    if record.exists():
        return
    ft = BASE / "mind" / str(seed) / name
    ref = json.loads((ft / "done.json").read_text())
    args, source, fresh = setup("mind", name, limits)
    args.seed = seed
    args.out = str(BASE)
    assert vars(args) == ref["config"] and source == ref["quantizer"]
    assert ref["name"] == name and len(ref["periods"]) == 3
    assert args.alignment_weight == 0 and not args.shuffle
    # setup.fresh seeds a new independent model. No trained weights are loaded.
    model = fresh()
    print("START", seed, name, p, len(data), limit, flush=True)
    stats = fit(model, data, limit, args.epochs, args.lr, args.batch, seed)
    assert model.aux_step == 0
    assert stats["targets"] == sum(
        stage["train"]["targets"] for stage in ref["periods"][:p]
    )
    scores = evaluate(model, test[p], limit, limits[p], args.batch, dst / f"{key}.npy")
    torch.save(model.state_dict(), dst / f"{key}.pt")
    args.out = str(ROOT)
    result = {
        "config": vars(args),
        "model": name,
        "strategy": "retrain",
        "period": p,
        "quantizer": source,
        "parameters": sum(x.numel() for x in model.parameters()),
        "train": stats,
        **scores,
    }
    record.write_text(json.dumps(result, indent=2) + "\n")
    print("END", seed, name, p, stats["seconds"], scores["all"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, choices=SEEDS[1:], required=True)
    args = ap.parse_args()
    train, test, limits = read_data(Path("cache/mind"), torch.device("cuda"))
    for p in (2, 3):
        data, limit = cumulative(train, limits, p)
        for seed in args.seeds:
            for name in MODELS:
                retrain(name, seed, p, data, limit, test, limits)
    print("COMPLETE")
