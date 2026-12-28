"""Check chronological updates, pair their effects, and decompose MIND by target item."""

import argparse
import json
from pathlib import Path

import numpy as np

from arrival import BASE, RATES, arrivals, schedule
from four_report import export
from mind_seeds import MODELS, SEEDS
from multitask import OUT
from rec_report import metrics
from report import paired

BASELINES = ["item", "atomic-rec", "item-align"]


def gain(r):
    return (r <= 10) / np.log2(1 + r)


def baseline(ds, p, model, seed=2026):
    if seed != 2026:
        root = BASE / ds / str(seed) / model
        record = json.loads((root / "done.json").read_text())
        assert record["config"]["seed"] == seed and record["name"] == model
        path = root / f"p{p}.npy"
        ref = record["periods"][p - 1]
    else:
        key = f"p{p}-" + ("base" if p == 1 else "ft")
        root = OUT / ds / str(seed) / model
        path = root / f"{key}.npy"
        ref = json.loads((root / f"{key}.json").read_text())
    rank = np.load(path)
    assert metrics(rank) == ref["all"]
    return rank


def summarize(ds, rows, pairs, updates, replicas, stories):
    root = Path("cache") / ds
    meta = json.loads((root / "meta.json").read_text())
    w = meta["window"]
    limits = [s["items"] for s in meta["periods"]]
    catalog = [json.loads(line)[0] for line in (root / "catalog.jsonl").open()]
    first = arrivals(ds)
    past = np.zeros(limits[-1], dtype=np.int64)
    batches = []
    for p in [1, 2, 3]:
        y, limit, user = np.loadtxt(
            root / f"{p}.tsv", dtype=np.int64, usecols=[w, w + 1, w + 2], unpack=True
        )
        old, end = limits[p - 1 : p + 1]
        assert len(y) == meta["periods"][p]["targets"] and np.all(y < limit)
        prev = np.bincount(
            np.loadtxt(root / f"{p - 1}.tsv", dtype=np.int64, usecols=w),
            minlength=len(past),
        )
        past += prev
        d = {
            "user": user,
            "target": y,
            "new": y >= old,
            "freq": past[y],
            "recent": prev[y],
            "stage": np.full(len(y), p),
        }
        plan = list(schedule(old, end, first[p - 1], limit))
        assert sum(b - a for a, b, _, _ in plan) == end - old
        for model in BASELINES:
            d[model] = baseline(ds, p, model)
        for name, lr in RATES.items():
            base = BASE / ds / name
            report = json.loads((base / "summary.json").read_text())[p - 1]
            rank = np.load(base / f"p{p}.npy")
            assert report["arrival_lr"] == lr and report["batches"] == len(plan) - 1
            assert report["steps"] == (len(plan) - 1 if lr else 0)
            assert report["updates"] == (end - old if lr else 0)
            assert report["all"] == metrics(rank) and report["new"] == metrics(
                rank[y >= old]
            )
            assert report["existing"] == metrics(rank[y < old])
            d[name] = rank
            updates.append(
                {
                    "dataset": ds,
                    "period": p,
                    "model": name,
                    "items": end - old,
                    "arrivals": len(plan) - 1,
                    "zero_query_arrivals": sum(
                        i == j and a != b for a, b, i, j in plan
                    ),
                    "lr": lr,
                    "steps": report["steps"],
                    "alignment_acc": report["new_alignment"]["acc"],
                    "exact": report["new_alignment"]["exact"],
                    "step_loss": report["mean_step_loss"],
                }
            )
        if ds == "mind":
            for seed in SEEDS:
                for model in MODELS:
                    d[f"{model}{seed}"] = baseline(ds, p, model, seed)
            # A non-personalized control using previous-window train targets only.
            order = np.argsort(-prev[:old], kind="stable")
            ranks = np.arange(1, len(prev) + 1)
            ranks[order] = np.arange(1, old + 1)
            d["popularity"] = ranks[y]
        for k in (*BASELINES, *RATES):
            assert d[k].shape == y.shape and np.all((d[k] >= 1) & (d[k] <= limit))
        batches.append(d)
    pooled = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    for p, d in zip([1, 2, 3, "pool"], [*batches, pooled]):
        for group, mask in [
            ("all", slice(None)),
            ("new", d["new"]),
            ("old", ~d["new"]),
        ]:
            for name in [*BASELINES, *RATES] + (["popularity"] if ds == "mind" else []):
                rank = d[name][mask]
                rows.append(
                    {
                        "dataset": ds,
                        "period": p,
                        "model": name,
                        "group": group,
                        **metrics(rank),
                        "hits100": int((rank <= 100).sum()),
                        "distinct_hits": len(np.unique(d["target"][mask][rank <= 10])),
                    }
                )
            for arm, ctrl in [
                ("history", "item"),
                ("online", "history"),
                ("fast", "history"),
                ("online", "item"),
                ("fast", "item"),
            ]:
                x, y, u = d[arm][mask], d[ctrl][mask], d["user"][mask]
                delta, lo, hi = paired(x, y, u)
                _, item_lo, item_hi = paired(x, y, d["target"][mask])
                pairs.append(
                    {
                        "dataset": ds,
                        "period": p,
                        "group": group,
                        "model": arm,
                        "control": ctrl,
                        "n": len(x),
                        "ndcg_delta_pp": delta,
                        "lower95_pp": lo,
                        "upper95_pp": hi,
                        "item_lower95_pp": item_lo,
                        "item_upper95_pp": item_hi,
                        "lost_top10": int(((x > 10) & (y <= 10)).sum()),
                        "gained_top10": int(((x <= 10) & (y > 10)).sum()),
                    }
                )
        if ds == "mind":
            decompose(p, d, catalog, replicas, stories)


def decompose(p, d, catalog, replicas, stories):
    f = d["freq"]
    groups = {
        "all": np.ones_like(f, dtype=bool),
        "new": d["new"],
        "old": ~d["new"],
        "old-0": (f == 0) & ~d["new"],
        "1-19": (f > 0) & (f < 20),
        "20-99": (f >= 20) & (f < 100),
        "100-499": (f >= 100) & (f < 500),
        "500+": f >= 500,
        "previous-window-500+": d["recent"] >= 500,
    }
    for seed in SEEDS:
        a, b = (d[f"{m}{seed}"] for m in MODELS)
        effect = gain(a) - gain(b)
        for group, mask in groups.items():
            if not mask.any():
                continue
            x, y = a[mask], b[mask]
            delta, lo, hi = paired(x, y, d["user"][mask])
            replicas.append(
                {
                    "seed": seed,
                    "period": p,
                    "group": group,
                    "n": len(x),
                    "item_ndcg": gain(x).mean(),
                    "atomic_ndcg": gain(y).mean(),
                    "item_hits": int((x <= 10).sum()),
                    "atomic_hits": int((y <= 10).sum()),
                    "item_top1": int((x == 1).sum()),
                    "atomic_top1": int((y == 1).sum()),
                    "delta_pp": delta,
                    "lower95_pp": lo,
                    "upper95_pp": hi,
                    "contribution_pp": float(effect[mask].sum() / len(a) * 100),
                }
            )
        if p == "pool":
            continue
        for key in np.unique(d["target"][(a <= 10) | (b <= 10)]):
            mask = d["target"] == key
            x, y = a[mask], b[mask]
            stories.append(
                {
                    "seed": seed,
                    "period": p,
                    "news_id": catalog[key],
                    "train_freq": int(f[mask][0]),
                    "prev_freq": int(d["recent"][mask][0]),
                    "test_targets": mask.sum(),
                    "item_hits": int((x <= 10).sum()),
                    "atomic_hits": int((y <= 10).sum()),
                    "item_top1": int((x == 1).sum()),
                    "atomic_top1": int((y == 1).sum()),
                    "item_median_rank": np.median(x),
                    "atomic_median_rank": np.median(y),
                    "sum_gain_delta": effect[mask].sum(),
                    "contribution_pp": effect[mask].sum() / len(a) * 100,
                }
            )
        assert np.isclose(
            sum(
                r["sum_gain_delta"]
                for r in stories
                if r["period"] == p and r["seed"] == seed
            ),
            effect.sum(),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("results/arrival"))
    dest = ap.parse_args().output
    outputs = {
        k: [] for k in ["metrics", "paired", "updates", "mind_seeds", "mind_news"]
    }
    for ds in ["mind", "beauty"]:
        summarize(ds, *outputs.values())
    for key, rows in outputs.items():
        export(dest / f"{key}.csv", rows)
        print(key, len(rows))
