"""Matched MIND seeds for the parallel Item CE comparison."""

import argparse
import json
from pathlib import Path

import numpy as np

from arrival_report import baseline
from conditional import folder
from four_report import export
from mind_seeds import SEEDS
from rec_report import metrics
from report import paired


def replicate():
    base = Path("cache/mind")
    meta = json.loads((base / "meta.json").read_text())
    w = meta["window"]
    ref = json.loads((folder("mind", "parallel42", 2026) / "trained.json").read_text())
    for seed in SEEDS:
        dst = folder("mind", "parallel42", seed)
        rec = json.loads((dst / "trained.json").read_text())
        assert (
            rec["config"] == {**ref["config"], "seed": seed}
            and rec["source"] == ref["source"]
        )
        events = []
        for p in (1, 2, 3):
            y, visible, user = np.loadtxt(
                base / f"{p}.tsv",
                dtype=np.int64,
                usecols=[w, w + 1, w + 2],
                unpack=True,
            )
            old = meta["periods"][p - 1]["items"]
            prev = np.loadtxt(base / f"{p - 1}.tsv", dtype=np.int64, usecols=w)
            recent = np.bincount(prev, minlength=meta["periods"][p]["items"])[y]
            fresh = y >= old
            assert not recent[fresh].any()
            r = np.load(dst / f"p{p}.npy")
            stage = rec["stages"][p - 1]
            assert (
                stage["targets"] == len(prev)
                and stage["hits"] == (r <= 10).sum()
                and np.isfinite(stage["losses"]).all()
                and len(stage["losses"]) == (3 if p == 1 else 1)
            )
            d = {
                "target": y,
                "user": user,
                "new": fresh,
                "recent": recent,
                "parallel42": r,
            }
            for name in ("item", "atomic-rec"):
                d[name] = baseline("mind", p, name, seed)
            for name in ("item", "atomic-rec", "parallel42"):
                assert (
                    d[name].shape == y.shape
                    and ((d[name] >= 1) & (d[name] <= visible)).all()
                )
            events.append(d)
        pool = {k: np.concatenate([d[k] for d in events]) for k in events[0]}
        for p, d in zip([1, 2, 3, "pool"], [*events, pool], strict=True):
            for g, mask in [
                ("all", slice(None)),
                ("new", d["new"]),
                ("old", ~d["new"]),
                ("old-hot", d["recent"] >= 500),
                ("old-other", (d["recent"] < 500) & ~d["new"]),
            ]:
                y = d["target"][mask]
                if not len(y):
                    continue
                for name in ("atomic-rec", "item", "parallel42"):
                    r = d[name][mask]
                    delta, lo, hi = paired(d["parallel42"][mask], r, d["user"][mask])
                    yield {
                        "seed": seed,
                        "period": p,
                        "group": g,
                        "model": name,
                        **metrics(r),
                        "top1": int((r == 1).sum()),
                        "distinct_hits": len(np.unique(y[r <= 10])),
                        "parallel42_minus_model_pp": delta,
                        "user_low": lo,
                        "user_high": hi,
                    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/conditional"))
    args = parser.parse_args()
    rows = list(replicate())
    export(args.output / "mind_seeds.csv", rows)
    for r in rows:
        if r["period"] == "pool" and r["group"] == "all":
            print(r["seed"], r["model"], r["hits"], r["ndcg10"])
