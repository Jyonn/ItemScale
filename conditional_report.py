"""Recompute top-ten metrics on exactly the same events for all arms."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ar_train import ROOT as AR
from arrival_report import baseline
from conditional import MODES, ROOT, catalog
from four_report import export
from multitask import collision_suffix
from rec_report import CONFIG, metrics
from report import paired
from run import best_rqvae
from suffix_report import categories

BASE = ("atomic-rec", "item", "rq4plus1")
BEAMS = ("serial50", "dual50", "cond41", "cond42", "cond44")
PAIRS = [
    ("parallel42", "item"),
    ("cond42", "cond44"),
    ("cond42", "cond41"),
    ("cond41", "serial50"),
    ("cond41", "dual50"),
    ("cond42", "parallel42"),
    ("cond44", "item"),
    ("cond41", "rq4plus1"),
    *((m, "atomic-rec") for m in MODES),
    *((m, m + "-sid") for m in MODES if m.startswith("cond")),
]


def audit(ds, tables):
    base = Path("cache") / ds
    meta = json.loads((base / "meta.json").read_text())
    w = meta["window"]
    limits = [stage["items"] for stage in meta["periods"]]
    raw, source = best_rqvae(base, limits, "loss")
    rq = [bytes(row) for row in raw[:, :4].tolist()]
    suffix = collision_suffix(raw[:, :4])[:, 4].numpy()
    runs = {}
    for name in MODES:
        record = json.loads((ROOT / ds / name / "trained.json").read_text())
        cfg = record["config"]
        assert record["source"] == source and all(
            cfg[k] == v for k, v in CONFIG.items()
        )
        assert (
            cfg["mode"] == name and cfg["layers"] == 4 and cfg["alignment_weight"] == 0
        )
        assert cfg["beam"] == (None if name == "parallel42" else 50)
        codes = catalog(raw, name)
        sha = hashlib.sha256(codes.numpy().tobytes()).hexdigest()
        assert cfg["code_sha256"] == sha
        assert len(np.unique(codes.numpy(), axis=0)) == len(codes)
        if name in ("cond42", "cond44"):
            assert len(np.unique(codes[:, 4:].numpy(), axis=0)) == len(codes)
        for p, n in enumerate(limits):
            assert (catalog(raw[:n], name) == codes[:n]).all()
            tables["catalog"].append(
                {
                    "dataset": ds,
                    "model": name,
                    "period": p,
                    "n": n,
                    "sid_groups": len(set(rq[:n])),
                    "max_group": int(suffix[:n].max()) + 1,
                    "aid_digits_used": [
                        len(np.unique(v)) for v in codes[:n, 4:].numpy().T
                    ],
                    "rows": cfg["rows"],
                    "parameters": cfg["parameters"],
                    "code_bytes": cfg["code_bytes"],
                    "code_sha256": hashlib.sha256(
                        codes[:n].numpy().tobytes()
                    ).hexdigest(),
                }
            )
        runs[name] = record["stages"]
        assert len(runs[name]) == 3
        for p, row in enumerate(runs[name], 1):
            assert row["targets"] == meta["periods"][p - 1]["targets"]
            assert (
                len(row["losses"]) == (3 if p == 1 else 1)
                and np.isfinite(row["losses"]).all()
            )
            tables["training"].append(
                {"dataset": ds, "model": name, "before_period": p, **row}
            )

    with Path("results/ar/metrics.csv").open() as f:
        ref = {
            (r["period"], r["group"], r["model"]): r
            for r in csv.DictReader(f)
            if r["dataset"] == ds
        }
    periods = []
    for p in (1, 2, 3):
        y, visible, user = np.loadtxt(
            base / f"{p}.tsv", dtype=np.int64, usecols=[w, w + 1, w + 2], unpack=True
        )
        assert (y < visible).all() and len(y) == meta["periods"][p]["targets"]
        d = {
            "target": y,
            "user": user,
            "new": y >= limits[p - 1],
            "category": categories(rq, suffix, y, visible),
        }
        for name in (*BASE, "parallel42"):
            r = (
                baseline(ds, p, name)
                if name in BASE
                else np.load(ROOT / ds / name / f"p{p}.npy")
            )
            assert r.shape == y.shape and ((r >= 1) & (r <= visible)).all()
            d[name] = np.minimum(r, 11)
        for name in BEAMS:
            path = (
                ROOT / ds / name / f"p{p}.npy"
                if name in MODES
                else AR / ds / name[:-2] / f"p{p}-b50.npy"
            )
            a = np.load(path).astype(np.int64)
            assert a.shape == (len(y), 6) and ((a[:, :2] >= 1) & (a[:, :2] <= 11)).all()
            assert (
                np.isin(a[:, 2:], [0, 1]).all()
                and (np.diff(a[:, 2:], axis=1) <= 0).all()
            )
            assert not ((a[:, :2] <= 10) & (a[:, 5:] == 0)).any()
            d[name], d[name + "-sid"], d[name + "-alive"] = a[:, 0], a[:, 1], a[:, 2:]
        for name in MODES:
            assert runs[name][p - 1]["hits"] == (d[name] <= 10).sum()
        periods.append(d)
    pool = {k: np.concatenate([d[k] for d in periods]) for k in periods[0]}
    for p, d in zip([1, 2, 3, "pool"], [*periods, pool], strict=True):
        for g, mask in [
            ("all", slice(None)),
            ("new", d["new"]),
            ("old", ~d["new"]),
            ("unique", d["category"] == 0),
            ("first", d["category"] == 1),
            ("later", d["category"] == 2),
        ]:
            y = d["target"][mask]
            if not len(y):
                continue
            row = {"dataset": ds, "period": p, "group": g}
            for name in (*BASE, "parallel42", *BEAMS, *(m + "-sid" for m in BEAMS)):
                r = d[name][mask]
                scores = metrics(r)
                del scores["recall100"]
                scores["distinct_hits"] = len(np.unique(y[r <= 10]))
                if name.split("-sid")[0] not in MODES:
                    check = ref[str(p), g, name]
                    assert all(
                        np.isclose(v, float(check[k]), atol=1e-12, rtol=0)
                        for k, v in scores.items()
                    )
                tables["metrics"].append({**row, "model": name, **scores})
                if name in BEAMS:
                    alive = d[name + "-alive"][mask]
                    tables["prefix"].append(
                        {
                            **row,
                            "model": name,
                            "n": len(y),
                            **{f"depth{i + 1}": n for i, n in enumerate(alive.sum(0))},
                            "top10": scores["hits"],
                        }
                    )
            if g not in ("all", "new", "old"):
                continue
            for a, b in PAIRS:
                x, z = d[a][mask], d[b][mask]
                delta, lo, hi = paired(x, z, d["user"][mask])
                _, il, ih = paired(x, z, y)
                tables["paired"].append(
                    {
                        **row,
                        "model": a,
                        "reference": b,
                        "ndcg10_pp": delta,
                        "user_low": lo,
                        "user_high": hi,
                        "item_low": il,
                        "item_high": ih,
                        "lost": int(((x > 10) & (z <= 10)).sum()),
                        "gained": int(((x <= 10) & (z > 10)).sum()),
                    }
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/conditional"))
    args = parser.parse_args()
    tables = {k: [] for k in ("catalog", "metrics", "prefix", "training", "paired")}
    for ds in ("beauty", "mind"):
        audit(ds, tables)
    for name, rows in tables.items():
        export(args.output / f"{name}.csv", rows)
        print(name, len(rows))
