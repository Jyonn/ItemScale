"""Compare incremental and cumulative training using matched time-based cohorts."""

import argparse
import json
from pathlib import Path

import numpy as np

from arrival import BASE
from dynamic import ROOT
from dynamic_skip import checkpoint
from four_report import export
from mind_seeds import MODELS, SEEDS
from multitask import OUT
from rec_report import CONFIG, metrics


def cohorts(y, limits, p, previous):
    earlier = y < limits[p - 2]
    current = y >= limits[p - 1]
    recent = ~(earlier | current)
    seen = np.isin(y, previous)
    assert not (current & seen).any()
    return {
        "all": np.ones(len(y), dtype=bool),
        "earlier": earlier,
        "previous": recent,
        "current": current,
        "previous-trained": recent & seen,
        "previous-no-target": recent & ~seen,
    }


def load(ds, seed, name, p, strategy, source):
    if seed != CONFIG["seed"] and strategy in ("ft", "base"):
        directory = BASE / ds / str(seed) / name
        record = json.loads((directory / "done.json").read_text())
        assert record["name"] == name
        row = record["periods"][p - 1]
        key = f"p{p}"
    else:
        parent = ROOT if strategy == "skip" or seed != CONFIG["seed"] else OUT
        directory = parent / ds / str(seed) / name
        key = f"p{p}-{strategy}"
        record = json.loads((directory / f"{key}.json").read_text())
        assert record["strategy"] == strategy and record["model"] == name
        row = record
    assert row["period"] == p and record.get("quantizer") == source
    if strategy == "skip":
        assert record["seed"] == seed and record["checkpoint"] == str(
            checkpoint(ds, seed, name, p)
        )
    else:
        cfg = record["config"]
        assert all(
            cfg[k] == v
            for k, v in {
                **CONFIG,
                "seed": seed,
                "layers": 4,
                "dataset": ds,
                "objective": "item" if name == "item" else "atomic",
                "alignment_weight": 0,
                "shuffle": False,
            }.items()
        )
    return row, np.load(directory / f"{key}.npy")


def item_gain(ids, scores):
    # Each observed target receives equal weight, regardless of repeat clicks.
    count = np.bincount(ids)
    gain = np.bincount(ids, weights=(scores <= 10) / np.log2(1 + scores))
    active = count > 0
    return (gain[active] / count[active]).mean()


def influence(y, ft, retrain):
    # Average over matched seeds first, then leave out one target at a time.
    def gain(r):
        return (r <= 10) / np.log2(1 + r)

    delta = (gain(np.stack(ft)) - gain(np.stack(retrain))).mean(0)
    count = np.bincount(y)
    active = np.flatnonzero(count)
    assert len(active) > 1
    part = np.bincount(y, weights=delta)
    excluded = (delta.sum() - part[active]) / (len(y) - count[active])
    largest = active[np.argmax(np.abs(excluded - delta.mean()))]
    return {
        "ndcg_delta": delta.mean(),
        "min_leave_one_out": excluded.min(),
        "max_leave_one_out": excluded.max(),
        "influential_id": int(largest),
        "events": int(count[largest]),
        "contribution": part[largest] / len(y),
    }


def collect(ds, seeds, periods, tables):
    base = Path("cache") / ds
    meta = json.loads((base / "meta.json").read_text())
    ref = json.loads(Path(f"results/2026/{ds}.json").read_text())
    assert all(ref[k] == v for k, v in meta.items())
    q = json.loads(Path("results/llama3-loss/config.json").read_text())["quantizers"][
        ds
    ]["rqvae-loss"]
    stages = meta["periods"]
    limits = [s["items"] for s in stages]
    w = meta["window"]
    with (base / "catalog.jsonl").open() as f:
        catalog = [json.loads(line)[0] for line in f]
    for p in [1, *periods]:
        y, avail = np.loadtxt(
            base / f"{p}.tsv", dtype=np.int64, usecols=[w, w + 1], unpack=True
        )
        assert (
            len(y) == stages[p]["targets"]
            and ((y >= 0) & (y < avail) & (avail <= limits[p])).all()
        )
        prev = np.loadtxt(base / f"{p - 1}.tsv", dtype=np.int64, usecols=w)
        assert prev.max() < limits[p - 1]
        groups = (
            cohorts(y, limits, p, prev)
            if p > 1
            else {"all": np.ones(len(y), dtype=bool)}
        )
        pairs = {name: {"ft": [], "retrain": []} for name in MODELS}
        for seed in seeds:
            for name in MODELS:
                for strategy in ("base",) if p == 1 else ("skip", "ft", "retrain"):
                    row, r = load(
                        ds, seed, name, p, strategy, q if name == "item" else None
                    )
                    assert r.shape == y.shape and ((r > 0) & (r <= avail)).all()
                    assert metrics(r) == row["all"]
                    if strategy in pairs[name]:
                        pairs[name][strategy].append(r)
                    new = y >= limits[p - 1]
                    assert (
                        metrics(r[new]) == row["new"] and metrics(r[~new]) == row["old"]
                    )
                    log = row["train"] or {}
                    count = {
                        "base": stages[0]["targets"],
                        "ft": len(prev),
                        "retrain": sum(s["targets"] for s in stages[:p]),
                        "skip": 0,
                    }[strategy]
                    epochs = {"base": 3, "ft": 1, "retrain": 3, "skip": 0}[strategy]
                    assert (
                        log.get("targets", 0) == count
                        and len(log.get("losses", [])) == epochs
                    )
                    assert np.isfinite(log.get("losses", [])).all()
                    key = {
                        "dataset": ds,
                        "period": p,
                        "model": name,
                        "seed": seed,
                        "strategy": strategy,
                    }
                    tables["training"].append(
                        {
                            **key,
                            "epochs": epochs,
                            "train_targets": count,
                            "target_presentations": count * epochs,
                            "steps": log.get("steps", 0),
                            "seconds": log.get("seconds", 0),
                            "losses": log.get("losses", []),
                        }
                    )
                    for group, mask in groups.items():
                        if not mask.any():
                            continue
                        scores = r[mask]
                        ids = y[mask]
                        hits = scores <= 10
                        freq = np.unique(ids[hits], return_counts=True)[1]
                        tables["metrics"].append(
                            {
                                **key,
                                "group": group,
                                **metrics(scores),
                                "distinct_targets": len(np.unique(ids)),
                                "distinct_hits": len(freq),
                                "most_hits_one_item": int(freq.max(initial=0)),
                                "item_ndcg10": item_gain(ids, scores),
                            }
                        )
        if p > 1:
            for name in MODELS:
                result = influence(y, **pairs[name])
                tables["influence"].append(
                    {
                        "dataset": ds,
                        "period": p,
                        "model": name,
                        "item": catalog[result.pop("influential_id")],
                        **result,
                    }
                )


def summarize(rows):
    by_key = {}
    for r in rows:
        key = tuple(r[k] for k in ("dataset", "period", "model", "group"))
        by_key.setdefault(key, {}).setdefault(r["strategy"], {})[r["seed"]] = r
    for (ds, p, name, g), arms in by_key.items():
        base = {"dataset": ds, "period": p, "model": name, "group": g}
        seeds = sorted(next(iter(arms.values())))

        def values(arm, k, arms=arms, seeds=seeds):
            return np.asarray([arms[arm][seed][k] for seed in seeds])

        assert all(sorted(a) == seeds for a in arms.values())
        assert len({r["n"] for arm in arms.values() for r in arm.values()}) == 1
        for strategy in arms:
            v = values(strategy, "ndcg10")
            yield {
                **base,
                "strategy": strategy,
                "seeds": len(seeds),
                "n": arms[strategy][seeds[0]]["n"],
                "ndcg10": v.mean(),
                "sd": v.std(ddof=1) if len(v) > 1 else "",
                **{
                    k: values(strategy, k).mean()
                    for k in (
                        "recall10",
                        "recall100",
                        "hits",
                        "distinct_hits",
                        "most_hits_one_item",
                        "item_ndcg10",
                    )
                },
            }
        if p == 1:
            continue
        for other in ("retrain", "skip"):
            ft = values("ft", "ndcg10")
            ref = values(other, "ndcg10")
            delta = ft - ref
            yield {
                **base,
                "reference": other,
                "seeds": len(seeds),
                "ft_minus_ref": delta.mean(),
                "relative_pct": 100 * (ft.mean() / ref.mean() - 1)
                if ref.mean()
                else "",
                "wins": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()),
                "min_delta": delta.min(),
                "max_delta": delta.max(),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/dynamic"))
    parser.add_argument(
        "--periods", type=int, choices=[2, 3], nargs="+", default=[2, 3]
    )
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    args = parser.parse_args()
    tables = {
        key: [] for key in ("metrics", "training", "summary", "paired", "influence")
    }
    collect("mind", args.seeds, args.periods, tables)
    collect("beauty", SEEDS[:1], args.periods, tables)
    for row in summarize(tables["metrics"]):
        tables["paired" if "reference" in row else "summary"].append(row)
    for name, rows in tables.items():
        export(args.output / f"{name}.csv", rows)
        print(name, len(rows))
