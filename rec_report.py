"""Verify event ranks on HDU, then export only aggregates and user-clustered contrasts."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from report import paired

RUN = Path("runs/llama3-rec")
SID = "rqvae-coll"
LOSS = "rqvae-loss"
MODELS = (SID, "atomic")


def options():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-loss", action="store_true")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    models = (LOSS, *MODELS) if args.include_loss else MODELS
    dst = args.output or Path(
        "results/llama3-loss" if args.include_loss else "results/llama3-rec"
    )
    dst.mkdir(exist_ok=True, parents=True)
    return models, dst


CONFIG = {
    "seed": 2026,
    "width": 128,
    "batch": 256,
    "epochs": 3,
    "ft_epochs": 1,
    "lr": 0.001,
    "ft_lr": 0.0003,
}


def metrics(rank):
    return {
        "n": len(rank),
        "hits": int((rank <= 10).sum()),
        "ndcg10": float(np.mean((rank <= 10) / np.log2(1 + rank))),
        "recall10": float(np.mean(rank <= 10)),
        "recall100": float(np.mean(rank <= 100)),
    }


def audit(ds, models=MODELS):
    cache = Path("cache") / ds
    meta = json.loads((cache / "meta.json").read_text())
    original = json.loads(Path(f"results/2026/{ds}.json").read_text())
    assert all(original[k] == v for k, v in meta.items())
    stages = meta["periods"]
    data = {}
    records = []
    sources = {}
    width = meta["window"]
    for p in [1, 2, 3]:
        y, limit, user = np.loadtxt(
            cache / f"{p}.tsv",
            dtype=np.int64,
            usecols=[width, width + 1, width + 2],
            unpack=True,
        )
        assert len(y) == stages[p]["targets"] and np.all(y < limit)
        new = y >= stages[p - 1]["items"]
        for mode in ["base"] if p == 1 else ["frozen", "ft", "retrain"]:
            stem = f"p{p}-{mode}"
            event = {"user": user, "new": new}
            for model in models:
                folder = RUN / ds / "2026" / model
                info = json.loads((folder / f"{stem}.json").read_text())
                assert (info["model"], info["period"], info["strategy"]) == (
                    model,
                    p,
                    mode,
                )
                assert info["config"]["dataset"] == ds
                assert all(info["config"][k] == v for k, v in CONFIG.items())
                if model != "atomic":
                    q = info["quantizer"]
                    expected = (
                        {"mind": 34, "beauty": 43}
                        if model == SID
                        else {"mind": 150, "beauty": 3056}
                    )
                    assert q["epoch"] == expected[ds]
                    assert Path(q["source"]).name == model.split("-")[1] + "-codes.pt"
                    assert sources.setdefault(model, q) == q
                rank = np.load(folder / f"{stem}.npy")
                assert rank.shape == limit.shape and np.all(
                    (rank >= 1) & (rank <= limit)
                )
                event[model] = rank
                train = info["train"] or {}
                expected = {
                    "base": stages[0]["targets"],
                    "frozen": 0,
                    "ft": stages[p - 1]["targets"],
                    "retrain": sum(s["targets"] for s in stages[:p]),
                }
                assert train.get("targets", 0) == expected[mode]
                assert (
                    len(train.get("losses", []))
                    == {"base": 3, "frozen": 0, "ft": 1, "retrain": 3}[mode]
                )
                for group, subset in [
                    ("all", rank),
                    ("new", rank[new]),
                    ("old", rank[~new]),
                ]:
                    summary = metrics(subset)
                    assert summary == info[group]
                    records.append(
                        dict(
                            dataset=ds,
                            model=model,
                            period=p,
                            strategy=mode,
                            group=group,
                            parameters=info["parameters"],
                            train_targets=expected[mode],
                            seconds=round(train.get("seconds", 0), 3),
                            steps=train.get("steps", 0),
                            **summary,
                        )
                    )
            data[p, mode] = event
    # Pool all targets, not the three period means. User ids are shared across periods.
    for path in ["ft", "retrain", "frozen"]:
        data["pool", path] = {
            k: np.concatenate([data[1, "base"][k], data[2, path][k], data[3, path][k]])
            for k in ("user", "new", *models)
        }
    contrasts = []

    def compare(p, mode, ref, left, right):
        a, b = data[p, mode], data[p, ref]
        assert np.array_equal(a["user"], b["user"]) and np.array_equal(
            a["new"], b["new"]
        )
        for name, mask in [("all", slice(None)), ("new", a["new"]), ("old", ~a["new"])]:
            x, y, u = a[left][mask], b[right][mask], a["user"][mask]
            delta, lo, hi = paired(x, y, u)
            contrasts.append(
                dict(
                    dataset=ds,
                    period=p,
                    strategy=mode,
                    model=left,
                    control=right,
                    control_strategy=ref,
                    group=name,
                    n=len(x),
                    users=len(np.unique(u)),
                    **{
                        f"{label}_{k}": v
                        for label, rank in [("left", x), ("right", y)]
                        for k, v in metrics(rank).items()
                        if k != "n"
                    },
                    ndcg10_delta_pp=delta,
                    lower95_pp=lo,
                    upper95_pp=hi,
                )
            )

    for p, mode in data:
        for left, right in combinations(models, 2):
            compare(p, mode, mode, left, right)
        if mode == "ft":
            for ref in ["retrain", "frozen"]:
                for model in models:
                    compare(p, mode, ref, model, model)
    return records, contrasts, sources if LOSS in models else sources[SID]


if __name__ == "__main__":
    models, dst = options()
    records, contrasts, sources = [], [], {}
    for ds in ["mind", "beauty"]:
        rows, tests, sources[ds] = audit(ds, models)
        records.extend(rows)
        contrasts.extend(tests)
    assert (len(records), len(contrasts)) == (
        (126, 288) if LOSS in models else (84, 132)
    )
    for file, rows in [("metrics", records), ("paired", contrasts)]:
        with (dst / f"{file}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (dst / "config.json").write_text(
        json.dumps({"training": CONFIG, "quantizers": sources}, indent=2) + "\n"
    )
    print(
        f"Verified {len(records) // 3} evaluations, {len(records)} metric groups and {len(contrasts)} paired contrasts."
    )
