"""Audit REC-only results and slice by RQ collisions visible at query time."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from arrival_report import baseline
from four_report import audit, export
from mind_seeds import SEEDS
from multitask import OUT, collision_suffix
from rec_report import CONFIG, metrics
from replay_four import replay
from run import best_rqvae

NAMES = ("atomic-rec", "item", "rq4plus1")


def categories(rq, suffix, target, visible):
    """Only the first item in each RQ group needs a visibility check for peers."""
    second = {c: i for i, c in enumerate(rq) if suffix[i] == 1}
    peer = np.array([second.get(c, len(rq)) for c in rq])[target] < visible
    later = suffix[target] > 0
    assert not (later & ~peer).any()
    return np.where(later, 2, peer.astype(int))


def diagnostics(ds, catalog, slices):
    root = Path("cache") / ds
    meta = json.loads((root / "meta.json").read_text())
    limits = [s["items"] for s in meta["periods"]]
    w = meta["window"]
    raw, source = best_rqvae(root, limits, "loss")
    codes = collision_suffix(raw[:, :4])
    source["sid_sha256"] = hashlib.sha256(codes.numpy().tobytes()).hexdigest()
    rq = [bytes(row) for row in raw[:, :4].tolist()]
    suffix = codes[:, 4].numpy()
    assert len(set(map(bytes, codes.tolist()))) == len(codes)
    counts = Counter()
    records = []
    base = OUT / ds / str(CONFIG["seed"])
    for p, end in enumerate(limits):
        old = limits[p - 1] if p else 0
        for idx in range(old, end):
            key = rq[idx]
            assert suffix[idx] == counts[key]
            counts[key] += 1
        assert np.array_equal(
            collision_suffix(raw[:end, :4]).numpy(), codes[:end].numpy()
        )
        catalog.append(
            {
                "dataset": ds,
                "period": p,
                "items": end,
                "added": end - old,
                "prefixes": len(counts),
                "shared_prefixes": sum(n > 1 for n in counts.values()),
                "max_group": max(counts.values()),
                "nonzero_suffix": end - len(counts),
                "new_nonzero": int((suffix[old:end] > 0).sum()),
                "rq_collision": 1 - len(counts) / end,
                "sid_collision": 0,
                "atomic_bytes": end * 128 * 2,
                "rq44_bytes": end * 8 + 8 * 256 * 128 * 2,
                "rq41_bytes": end * 5 + 5 * 256 * 128 * 2,
            }
        )
        if not p:
            continue
        stem = f"p{p}-" + ("base" if p == 1 else "ft")
        y, available = np.loadtxt(
            root / f"{p}.tsv", dtype=np.int64, usecols=[w, w + 1], unpack=True
        )
        for mode in ["base"] if p == 1 else ["ft", "frozen", "retrain"]:
            record = json.loads((base / "rq4plus1" / f"p{p}-{mode}.json").read_text())
            assert record["quantizer"] == source
            assert record["config"]["suffix"] == "same-prefix-admission-ordinal"
        batch = {
            "target": y,
            "new": y >= old,
            "category": categories(rq, suffix, y, available),
        }
        for name in NAMES:
            batch[name] = np.load(base / name / f"{stem}.npy")
        records.append(batch)
    pooled = {k: np.concatenate([d[k] for d in records]) for k in records[0]}
    for p, d in zip([1, 2, 3, "pool"], [*records, pooled], strict=True):
        for group, mask in [
            ("all", np.ones_like(d["new"])),
            ("new", d["new"]),
            ("old", ~d["new"]),
        ]:
            for label, select in [
                ("all", mask),
                ("unique", mask & (d["category"] == 0)),
                ("first", mask & (d["category"] == 1)),
                ("later", mask & (d["category"] == 2)),
            ]:
                if not select.any():
                    continue
                for name in NAMES:
                    r = d[name][select]
                    target = d["target"][select]
                    slices.append(
                        {
                            "dataset": ds,
                            "period": p,
                            "model": name,
                            "group": group,
                            "prefix": label,
                            **metrics(r),
                            "hits100": int((r <= 100).sum()),
                            "distinct": len(np.unique(target)),
                            "distinct_hits": len(np.unique(target[r <= 10])),
                        }
                    )


def new_hits(ds):
    root = Path("cache") / ds
    meta = json.loads((root / "meta.json").read_text())
    keys = [
        json.loads(row)[0] for row in (root / "catalog.jsonl").read_text().splitlines()
    ]
    for p in (1, 2, 3):
        y = np.loadtxt(root / f"{p}.tsv", dtype=np.int64, usecols=meta["window"])
        new = y >= meta["periods"][p - 1]["items"]
        for seed in SEEDS if ds == "mind" else (CONFIG["seed"],):
            for name in NAMES:
                rank = baseline(ds, p, name, seed)
                for item, n in Counter(y[new & (rank <= 10)]).most_common():
                    yield {
                        "dataset": ds,
                        "period": p,
                        "seed": seed,
                        "model": name,
                        "item": keys[item],
                        "positives": int((y == item).sum()),
                        "hits": n,
                    }


def replicas():
    root = Path("cache/mind")
    meta = json.loads((root / "meta.json").read_text())
    limits = [s["items"] for s in meta["periods"]]
    cols = [meta["window"], meta["window"] + 1]
    y, visible = zip(
        *(
            np.loadtxt(root / f"{p}.tsv", dtype=np.int64, usecols=cols, unpack=True)
            for p in (1, 2, 3)
        ),
        strict=True,
    )
    target = np.concatenate(y)
    new = np.concatenate([x >= n for x, n in zip(y, limits[:3], strict=True)])
    for seed in SEEDS:
        for name in NAMES:
            rank = np.concatenate([baseline("mind", p, name, seed) for p in (1, 2, 3)])
            assert rank.shape == target.shape and np.all(
                (rank >= 1) & (rank <= np.concatenate(visible))
            )
            for label, mask in [("all", slice(None)), ("new", new), ("old", ~new)]:
                r = rank[mask]
                yield {
                    "dataset": "mind",
                    "seed": seed,
                    "model": name,
                    "group": label,
                    **metrics(r),
                    "hits100": int((r <= 100).sum()),
                    "distinct_hits": len(np.unique(target[mask][r <= 10])),
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/suffix"))
    out = parser.parse_args().output
    tables = {
        k: [] for k in ("metrics", "paired", "training", "replay", "catalog", "groups")
    }
    for ds in ("mind", "beauty"):
        for k, values in zip(
            ["metrics", "paired", "training"], audit(ds, NAMES), strict=True
        ):
            tables[k].extend(values)
        diagnostics(ds, tables["catalog"], tables["groups"])
        tables["replay"].extend(
            {"seed": CONFIG["seed"], **row} for row in replay(ds, NAMES)
        )
    tables["mind_seeds"] = list(replicas())
    tables["new_hits"] = [r for ds in ("mind", "beauty") for r in new_hits(ds)]
    for seed in SEEDS[1:]:
        tables["replay"].extend(
            {"seed": seed, **row} for row in replay("mind", ("rq4plus1",), seed=seed)
        )
    for name, rows in tables.items():
        export(out / f"{name}.csv", rows)
    print(
        "Verified", sum(r["tested"] for r in tables["replay"]), "rankings", flush=True
    )
