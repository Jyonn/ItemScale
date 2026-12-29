"""Audit the selected checkpoints and compare both recipes on identical test suffixes."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from dynamic_report import cohorts, influence, item_gain, load, summarize
from four_report import export
from mind_seeds import MODELS as BASELINES
from multitask import collision_suffix
from period_split import digest, manifest
from period_train import CASES, MODELS, STAGES, folder, prior
from prepare import WINDOW as W
from rec_report import metrics
from run import best_rqvae
from suffix_report import categories


def contrasts(rows):
    """Compare models on the same events and seeds, separately from FT vs retrain."""
    buckets = {}
    for row in rows:
        key = tuple(row[k] for k in ("dataset", "period", "strategy", "group"))
        by_seed = buckets.setdefault(key, {}).setdefault(row["model"], {})
        assert row["seed"] not in by_seed
        by_seed[row["seed"]] = row
    for (ds, p, strategy, group), arms in buckets.items():
        seeds = sorted(arms["item"])
        assert set(arms) == set(MODELS)
        assert all(sorted(a) == seeds for a in arms.values())
        assert len({v["n"] for a in arms.values() for v in a.values()}) == 1
        scores = {m: np.array([a[s]["ndcg10"] for s in seeds]) for m, a in arms.items()}
        for m, ref in (
            ("rq4plus1", "item"),
            ("rq4plus1", "atomic-rec"),
            ("item", "atomic-rec"),
        ):
            delta = scores[m] - scores[ref]
            baseline = scores[ref].mean()
            yield {
                "dataset": ds,
                "period": p,
                "strategy": strategy,
                "group": group,
                "model": m,
                "reference": ref,
                "seeds": len(seeds),
                "ndcg_delta": delta.mean(),
                "delta_sd": delta.std(ddof=1) if len(seeds) > 1 else "",
                "relative_pct": 100 * delta.mean() / baseline if baseline else "",
                "wins": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()),
                "min_delta": delta.min(),
                "max_delta": delta.max(),
            }


def verify(dst, key, cut, y, visible, limits, counts, source, tables):
    ds, p, name, seed, method = key
    ft = method == "ft"
    row = json.loads((dst / "result.json").read_text())
    header = {"dataset": ds, "period": p, "model": name, "seed": seed, "method": method}
    expected = {
        "split": cut,
        "source": source,
        "layers": 4,
        "batch": 256,
        "width": 128,
        "lr": 3e-4 if ft else 1e-3,
        "rng": seed + p if ft else seed,
        "patience": 5 if ft else 10,
        "train_targets": counts[p - 1] if ft else sum(counts[:p]),
        "init_sha": digest(prior(ds, seed, name, p) / "best.pt") if ft else None,
        "best_sha": digest(dst / "best.pt"),
        "train_limit": limits[p - 1],
    }
    for field, value in {**header, **expected}.items():
        assert row[field] == value, (key, field)
    curve = [
        json.loads(line) for line in (dst / "curve.jsonl").read_text().splitlines()
    ]
    assert [r["epoch"] for r in curve] == list(range(0 if ft else 1, row["epochs"] + 1))
    best = curve[0]
    for i, r in enumerate(curve):
        assert r["n"] == cut["valid"] and math.isfinite(r["valid_ce"])
        assert all(math.isfinite(r[k]) for k in ("ndcg10", "recall10", "recall100"))
        if r["epoch"]:
            assert math.isfinite(r["train_ce"]) and r["steps"] == math.ceil(
                row["train_rows"] / 256
            )
        if r["ndcg10"] > best["ndcg10"]:
            best = r
        assert (r["epoch"] - best["epoch"] == row["patience"]) == (i == len(curve) - 1)
        tables["curves"].append({**header, **r})
    assert best["epoch"] == row["best_epoch"] and best["ndcg10"] == row["best_ndcg10"]
    assert sum(r["steps"] for r in curve) == row["steps"]
    k = cut["valid"]
    valid = np.load(dst / "valid.npy")
    assert valid.shape == (k,) and ((valid >= 1) & (valid <= visible[:k])).all()
    assert all(best[a] == v for a, v in metrics(valid).items())
    tables["training"].append(
        {
            **header,
            **{
                k: row[k]
                for k in (
                    "train_targets",
                    "train_rows",
                    "lr",
                    "patience",
                    "epochs",
                    "best_epoch",
                    "best_ndcg10",
                    "steps",
                    "init_sha",
                    "best_sha",
                )
            },
            "selected_steps": sum(
                r["steps"] for r in curve if r["epoch"] <= best["epoch"]
            ),
            "train_s": sum(r["train_s"] for r in curve),
            "valid_s": sum(r["valid_s"] for r in curve),
        }
    )
    new = y[k:] >= limits[p - 1]
    results = {}
    for arm in ["test", "skip"] if ft else ["test"]:
        r = np.load(dst / f"{arm}.npy")
        assert r.shape == new.shape and ((r >= 1) & (r <= visible[k:])).all()
        assert metrics(r) == row[arm]["all"]
        for mask, group in ((new, "new"), (~new, "old")):
            assert (metrics(r[mask]) if mask.any() else {"n": 0}) == row[arm][group]
        results[method if arm == "test" else "skip"] = r
    if ft and not best["epoch"]:
        np.testing.assert_array_equal(results["ft"], results["skip"])
    return results


def report(cases, *, include_fixed=True):
    tables = {
        name: []
        for name in (
            "splits",
            "training",
            "curves",
            "metrics",
            "summary",
            "paired",
            "influence",
            "fixed",
        )
    }
    for ds in dict.fromkeys(ds for ds, _ in cases):
        seeds = [s for d, s in cases if d == ds]
        base = Path("cache") / ds
        meta = json.loads((base / "meta.json").read_text())
        stages = meta["periods"]
        counts = [r["targets"] for r in stages]
        limits = [r["items"] for r in stages]
        q = json.loads(Path("results/llama3-loss/config.json").read_text())[
            "quantizers"
        ][ds]["rqvae-loss"]
        raw, source = best_rqvae(base, limits, "loss")
        if include_fixed:
            assert source == q
        q = source
        codes = collision_suffix(raw[:, :4]).numpy()
        assert np.unique(codes, axis=0).shape == codes.shape
        for end in limits:
            np.testing.assert_array_equal(
                codes[:end], collision_suffix(raw[:end, :4]).numpy()
            )
        sources = {
            "atomic-rec": None,
            "item": q,
            "rq4plus1": {
                **q,
                "sid_sha256": hashlib.sha256(codes.tobytes()).hexdigest(),
            },
        }
        prefixes = [bytes(r) for r in codes[:, :4].tolist()]
        catalog = [
            json.loads(line)[0]
            for line in (base / "catalog.jsonl").read_text().splitlines()
        ]
        for p, cut in enumerate(manifest(ds), 1):
            assert (
                cut["period"] == p
                and cut["valid_end"] < cut["test_start"]
                and cut["n"] == counts[p]
            )
            tables["splits"].append(cut)
            k = cut["valid"]
            y, visible = np.loadtxt(
                base / f"{p}.tsv", dtype=np.int64, usecols=(W, W + 1), unpack=True
            )
            assert ((y >= 0) & (y < visible) & (visible <= limits[p])).all() and len(
                y
            ) == k + cut["test"]
            target = y[k:]
            if p == 1:
                groups = {
                    "all": np.ones(len(target), dtype=bool),
                    "current": target >= limits[0],
                    "earlier": target < limits[0],
                }
            else:
                prev = np.loadtxt(base / f"{p - 1}.tsv", dtype=np.int64, usecols=W)
                groups = cohorts(target, limits, p, prev)
            kind = categories(prefixes, codes[:, 4], target, visible[k:])
            for i, label in enumerate(("rq-single", "rq-first", "rq-later")):
                groups[label] = kind == i
            for name in MODELS:
                source = sources[name]
                pairs = {"ft": [], "retrain": []}
                for seed in seeds:
                    results = {}
                    for period, method in STAGES:
                        if period != p:
                            continue
                        dst = folder(ds, seed, name, p, method)
                        results.update(
                            verify(
                                dst,
                                (ds, p, name, seed, method),
                                cut,
                                y,
                                visible,
                                limits,
                                counts,
                                source,
                                tables,
                            )
                        )
                    for strategy, r in results.items():
                        key = {
                            "dataset": ds,
                            "period": p,
                            "model": name,
                            "seed": seed,
                            "strategy": strategy,
                        }
                        if strategy in pairs:
                            pairs[strategy].append(r)
                        # Only the original two baselines have all fixed-epoch controls.
                        if (
                            include_fixed
                            and name in BASELINES
                            and (ds == "mind" or seed == 2026)
                        ):
                            ref, baseline = load(ds, seed, name, p, strategy, source)
                            assert metrics(baseline) == ref["all"] and len(
                                baseline
                            ) == len(y)
                            tables["fixed"].append({**key, **metrics(baseline[k:])})
                        for g, mask in groups.items():
                            if not mask.any():
                                continue
                            v = r[mask]
                            ids = target[mask]
                            freq = np.unique(ids[v <= 10], return_counts=True)[1]
                            tables["metrics"].append(
                                {
                                    **key,
                                    "group": g,
                                    **metrics(v),
                                    "distinct_hits": len(freq),
                                    "most_hits_one_item": int(freq.max(initial=0)),
                                    "item_ndcg10": item_gain(ids, v),
                                }
                            )
                if p > 1:
                    effect = influence(target, **pairs)
                    tables["influence"].append(
                        {
                            "dataset": ds,
                            "period": p,
                            "model": name,
                            "item": catalog[effect.pop("influential_id")],
                            **effect,
                        }
                    )
    for row in summarize(tables["metrics"]):
        tables["paired" if "reference" in row else "summary"].append(row)
    tables["contrasts"] = list(contrasts(tables["metrics"]))
    assert len(tables["training"]) == len(cases) * len(MODELS) * len(STAGES)
    return tables


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("results/period"))
    ap.add_argument("--completed", action="store_true")
    args = ap.parse_args()
    cases = [
        (ds, s)
        for ds, s in CASES
        if not args.completed
        or all(
            (folder(ds, s, n, p, m) / "result.json").exists()
            for n in MODELS
            for p, m in STAGES
        )
    ]
    assert cases
    for table, rows in report(cases).items():
        if not rows and args.completed and table == "fixed":
            continue
        export(args.output / f"{table}.csv", rows)
        print(table, len(rows))
