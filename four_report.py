"""Audit rolling recommendation ranks and isolate the effects of alignment and task markers."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from multitask import OUT, VARIANTS
from rec_report import CONFIG, metrics
from report import paired

ARMS = ("atomic", "rqvae-loss", *(k for k in VARIANTS if k != "rq4plus1"))
CONTRASTS = [
    ("atomic-rec", "atomic"),
    ("token", "rqvae-loss"),
    ("item", "token"),
    ("mixed", "token"),
    ("mixed", "item"),
    ("item", "shuffled"),
    ("rq4plus1", "item"),
    *[(m + "-align", m) for m in ["token", "item", "mixed"]],
    *[(m, "atomic-rec") for m in VARIANTS if m != "atomic-rec"],
]
ROOT = Path("results/four")


def export(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def groups(d):
    return [("all", slice(None)), ("new", d["new"]), ("old", ~d["new"])]


def audit(ds, arms=ARMS):
    root = Path("cache") / ds
    meta = json.loads((root / "meta.json").read_text())
    ref = json.loads(Path(f"results/2026/{ds}.json").read_text())
    assert all(ref[k] == v for k, v in meta.items())
    stages = meta["periods"]
    q = json.loads(Path("results/llama3-loss/config.json").read_text())["quantizers"][
        ds
    ]["rqvae-loss"]
    table = {}
    records = []
    jobs = []
    comparisons = []
    w = meta["window"]
    for p in range(1, 4):
        y, avail, user = np.loadtxt(
            root / f"{p}.tsv", dtype=np.int64, usecols=[w, w + 1, w + 2], unpack=True
        )
        assert np.all(y < avail) and len(y) == stages[p]["targets"]
        for mode in ["base"] if p == 1 else ["frozen", "ft", "retrain"]:
            entry = {"new": y >= stages[p - 1]["items"], "user": user}
            key = f"p{p}-{mode}"
            for name in arms:
                folder = OUT / ds / str(CONFIG["seed"]) / name
                r = json.loads((folder / f"{key}.json").read_text())
                cfg = r["config"]
                assert (cfg["dataset"], r["model"], r["period"], r["strategy"]) == (
                    ds,
                    name,
                    p,
                    mode,
                )
                assert cfg["layers"] == 4 and all(
                    cfg[k] == v for k, v in CONFIG.items()
                )
                if name in VARIANTS:
                    assert (
                        cfg["objective"],
                        cfg["alignment_weight"],
                        cfg["shuffle"],
                    ) == VARIANTS[name]
                    assert cfg["task_ids"] == {"REC": 0, "ALIGN": 1}
                if not name.startswith("atomic"):
                    assert all(r["quantizer"][k] == v for k, v in q.items())
                    if name == "shuffled":
                        assert r["quantizer"]["permuted_sha256"] != q["code_sha256"]
                rank = np.load(folder / f"{key}.npy")
                assert rank.shape == y.shape and np.all((rank >= 1) & (rank <= avail))
                entry[name] = rank
                train = r["train"] or {}
                expected = {
                    "base": stages[0]["targets"],
                    "ft": stages[p - 1]["targets"],
                    "retrain": sum(s["targets"] for s in stages[:p]),
                    "frozen": 0,
                }
                losses = train.get("losses", [])
                assert train.get("targets", 0) == expected[mode]
                assert (
                    len(losses) == {"base": 3, "ft": 1, "retrain": 3, "frozen": 0}[mode]
                    and np.isfinite(losses).all()
                )
                jobs.append(
                    {
                        "dataset": ds,
                        "model": name,
                        "period": p,
                        "strategy": mode,
                        "parameters": r["parameters"],
                        "targets": expected[mode],
                        "steps": train.get("steps", 0),
                        "seconds": round(train.get("seconds", 0), 3),
                        "losses": json.dumps(losses),
                    }
                )
                for group, mask in groups(entry):
                    assert metrics(rank[mask]) == r[group]
            table[p, mode] = entry
    for mode in ("ft", "frozen", "retrain"):
        table["pool", mode] = {
            key: np.concatenate(
                [table[1, "base"][key], table[2, mode][key], table[3, mode][key]]
            )
            for key in ("new", "user", *arms)
        }
    for (p, mode), entry in table.items():
        for group, mask in groups(entry):
            for name in arms:
                records.append(
                    dict(
                        dataset=ds,
                        model=name,
                        period=p,
                        strategy=mode,
                        group=group,
                        **metrics(entry[name][mask]),
                    )
                )
            pairs = [(a, b, mode) for a, b in CONTRASTS if a in arms and b in arms]
            if mode == "ft":
                pairs.extend(
                    (m, m, ctrl) for m in arms for ctrl in ["retrain", "frozen"]
                )
            for a, b, other in pairs:
                left = entry[a][mask]
                right = table[p, other][b][mask]
                u = entry["user"][mask]
                delta, lo, hi = paired(left, right, u)
                comparisons.append(
                    {
                        "dataset": ds,
                        "period": p,
                        "strategy": mode,
                        "group": group,
                        "model": a,
                        "control": b,
                        "control_strategy": other,
                        "n": len(u),
                        "ndcg10_delta_pp": delta,
                        "lower95_pp": lo,
                        "upper95_pp": hi,
                    }
                )
    assert len(records) == len(arms) * 30 and len(jobs) == len(arms) * 7
    return records, comparisons, jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=ROOT)
    args = ap.parse_args()
    for key, rows in zip(
        ["metrics", "paired", "training"],
        zip(audit("mind"), audit("beauty"), strict=True),
        strict=True,
    ):
        export(args.output / (key + ".csv"), rows[0] + rows[1])
        print(key, len(rows[0]) + len(rows[1]))
