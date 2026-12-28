"""Verify matched MIND runs and quantify stability across training seeds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from conditional import RECIPES, folder
from four_report import export
from mind_seeds import SEEDS
from rec_report import metrics
from run import warmup_cosine

ROOT = Path("cache/mind")
CONTROLS = ("atomic-rec", "item", "parallel42")
TRIALS = ("cosine", "cosine-long")


def stages():
    meta = json.loads((ROOT / "meta.json").read_text())
    w = meta["window"]
    past = np.loadtxt(ROOT / "0.tsv", dtype=np.int64, usecols=w)
    data = []
    for p in (1, 2, 3):
        y, visible = np.loadtxt(
            ROOT / f"{p}.tsv", dtype=np.int64, usecols=(w, w + 1), unpack=True
        )
        old = meta["periods"][p - 1]["items"]
        end = meta["periods"][p]["items"]
        assert (
            len(past) == meta["periods"][p - 1]["targets"]
            and len(y) == meta["periods"][p]["targets"]
        )
        assert np.all((y >= 0) & (y < visible) & (visible <= end))
        freq = np.bincount(past, minlength=end)[y]
        data.append({"y": y, "visible": visible, "new": y >= old, "hot": freq >= 500})
        past = y
    return data


def audit(recipe, seed, data, logs):
    parent = folder("mind", "parallel42", seed)
    fixed = json.loads((parent / "trained.json").read_text())
    dst = folder("mind", "parallel42", seed, recipe)
    trial = json.loads((dst / "trained.json").read_text())
    cfg = trial["config"]
    assert trial["source"] == fixed["source"]
    assert cfg == {
        **fixed["config"],
        **RECIPES[recipe],
        "recipe": recipe,
        "history_schedule": {"warmup": 0.10, "floor": 1e-5},
        "ft_schedule": {"warmup": 0.05, "floor": 1e-6},
    }
    assert (
        cfg["seed"] == seed
        and cfg["mode"] == "parallel42"
        and cfg["alignment_weight"] == 0
    )
    results = []
    for p, (d, stage, ref) in enumerate(
        zip(data, trial["stages"], fixed["stages"], strict=True), 1
    ):
        prefix = "" if p == 1 else "ft_"
        epochs = cfg[prefix + "epochs"]
        lr = cfg[prefix + "lr"]
        plan = cfg["history_schedule" if p == 1 else "ft_schedule"]
        steps = ref["steps"] // len(ref["losses"]) * epochs
        rates = warmup_cosine(steps, lr, **plan)
        assert stage["steps"] == steps and stage["targets"] == ref["targets"]
        assert (
            stage["first_lr"] == rates[0]
            and stage["peak_lr"] == lr
            and stage["last_lr"] == plan["floor"]
        )
        assert stage["warmup_steps"] == rates.index(lr) + 1
        assert len(stage["losses"]) == epochs and np.isfinite(stage["losses"]).all()
        r = np.load(dst / f"p{p}.npy")
        assert r.shape == d["y"].shape and np.issubdtype(r.dtype, np.integer)
        assert ((r >= 1) & (r <= d["visible"])).all() and (r <= 10).sum() == stage[
            "hits"
        ]
        logs.append({"model": recipe, "seed": seed, "before_period": p, **stage})
        results.append(r)
    return results


def summarize(rows):
    groups = {}
    for r in rows:
        key = (str(r["period"]), r["group"], r["model"])
        groups.setdefault(key, []).append(r)
    for (period, group, model), records in groups.items():
        assert sorted(int(r["seed"]) for r in records) == list(SEEDS)
        assert len({int(r["n"]) for r in records}) == 1
        v = np.array([float(r["ndcg10"]) for r in records])
        row = {
            "period": period,
            "group": group,
            "model": model,
            "n": records[0]["n"],
            "ndcg10": v.mean(),
            "sd": v.std(ddof=1),
            "cv_pct": 100 * v.std(ddof=1) / v.mean() if v.mean() else "",
            "minimum": v.min(),
            "median": np.median(v),
            "maximum": v.max(),
        }
        for metric in ("hits", "distinct_hits", "top1", "recall10", "recall100"):
            row[metric] = np.mean([float(r[metric]) for r in records])
        yield row


def collect(recipes):
    data = stages()
    pool = {k: np.concatenate([d[k] for d in data]) for k in data[0]}
    keys = (
        "seed",
        "period",
        "group",
        "model",
        "n",
        "hits",
        "ndcg10",
        "recall10",
        "recall100",
        "top1",
        "distinct_hits",
    )
    with Path("results/conditional/mind_seeds.csv").open() as f:
        rows = [
            {k: r[k] for k in keys} for r in csv.DictReader(f) if r["model"] in CONTROLS
        ]
    counts = {(str(r["period"]), r["group"]): int(r["n"]) for r in rows}
    logs = []
    for recipe in recipes:
        for seed in SEEDS:
            ranks = audit(recipe, seed, data, logs)
            for p, d, r in zip(
                (1, 2, 3, "pool"),
                [*data, pool],
                [*ranks, np.concatenate(ranks)],
                strict=True,
            ):
                for g, mask in [
                    ("all", slice(None)),
                    ("new", d["new"]),
                    ("old", ~d["new"]),
                    ("old-hot", d["hot"]),
                    ("old-other", ~d["hot"] & ~d["new"]),
                ]:
                    v = r[mask]
                    if not len(v):
                        continue
                    assert len(v) == counts[str(p), g]
                    rows.append(
                        {
                            "seed": seed,
                            "period": p,
                            "group": g,
                            "model": recipe,
                            **metrics(v),
                            "top1": int((v == 1).sum()),
                            "distinct_hits": len(np.unique(d["y"][mask][v <= 10])),
                        }
                    )
    summary = list(summarize(rows))
    assert len(summary) == len(counts) * (len(CONTROLS) + len(recipes))
    return {"metrics": rows, "training": logs, "summary": summary}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("results/schedule"))
    ap.add_argument("--recipes", choices=TRIALS, nargs="+", default=TRIALS)
    args = ap.parse_args()
    tables = collect(args.recipes)
    for name, rows in tables.items():
        export(args.output / f"{name}.csv", rows)
    for r in tables["summary"]:
        if r["period"] == "pool" and r["group"] == "all":
            print(r)
