"""Paired rolling tests, active-row checks, and stable full-sort replay."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from address_only import ARMS, MULTI, ROOT, Plan
from arrival import BASE, RATES, arrivals, schedule
from arrival_report import baseline
from audit_arrival import replay
from encode import address
from four_report import export, groups
from rec_report import CONFIG, metrics
from report import paired

MATCHED = [
    ("warm", "history"),
    ("warm-low", "history"),
    ("strict", "strict-history"),
    ("warm-e3", "history"),
    ("strict-e3", "strict-history-e3"),
]
PAIRS = (
    MATCHED
    + [
        ("warm-e3", "warm"),
        ("strict-e3", "strict"),
        ("strict-history-e3", "strict-history"),
        ("warm-e3", "item"),
        ("strict-e3", "item"),
        ("warm", "fast"),
        ("warm-low", "online"),
        ("strict-history", "item"),
        ("strict", "item"),
        ("warm", "item"),
        ("warm-low", "item"),
    ]
    + [(arm, "atomic-rec") for arm in ("item", *RATES, *ARMS)]
)


def verify(ds, p, old, end, plan, folder, arm, y, visible, updates):
    root = folder / ds / arm
    row = json.loads((root / "summary.json").read_text())[p - 1]
    lr = (ARMS if folder == ROOT else RATES)[arm]
    rounds = Plan(arm).epochs if arm in ARMS else 1
    steps = (len(plan) - 1) * rounds if lr else 0
    assert (row["dataset"], row["period"], row["arm"]) == (ds, p, arm)
    assert row["arrival_lr"] == lr and row["batches"] == len(plan) - 1
    assert row["steps"] == steps and row["updates"] == (end - old if lr else 0)
    assert (row["old"], row["end"]) == (old, end)
    ranks = np.load(root / f"p{p}.npy")
    assert ranks.shape == y.shape and np.all((ranks >= 1) & (ranks <= visible))
    assert metrics(ranks) == row["all"] and metrics(ranks[y >= old]) == row["new"]
    assert metrics(ranks[y < old]) == row["existing"]
    if folder == ROOT:
        init = row["initial"]
        assert init["source"] == ("history" if arm.startswith("warm") else "address")
        if arm in MULTI:
            assert row["arrival_epochs"] == (rounds if lr else 0)
            assert row["item_visits"] == row["updates"] * rounds
            assert len(row["epoch_loss"]) == row["arrival_epochs"]
            if lr:
                np.testing.assert_allclose(
                    np.mean(row["epoch_loss"]), row["mean_step_loss"], rtol=1e-5
                )
            if init["source"] == "address":
                assert len(init["trace"]) == rounds
        if "freeze" in init and p == 1:
            check(
                ds,
                arm,
                0,
                0,
                old,
                init["freeze"],
                rounds * ((old + CONFIG["batch"] - 1) // CONFIG["batch"]),
                updates,
            )
        if lr:
            check(
                ds,
                arm,
                p,
                old,
                end,
                row["freeze"],
                steps,
                updates,
                row["new_alignment"],
                lr,
            )
        else:
            assert row["freeze"] is None
    return ranks


def trace_rows(ds):
    """History is item-weighted. Admission loss is averaged over timestamps."""
    for arm in MULTI:
        path = ROOT / ds / arm / "summary.json"
        records = json.loads(path.read_text())
        init = records[0]["initial"]
        assert all(row["initial"] == init for row in records)
        info = {"dataset": ds, "model": arm}
        for i, t in enumerate(init.get("trace", []), 1):
            yield {
                **info,
                "period": 0,
                "epoch": i,
                "loss": t["loss"],
                "slot_acc": t["acc"],
                "exact": t["exact"],
            }
        for row in records:
            for i, loss in enumerate(row["epoch_loss"], 1):
                # Period-end alignment is observed only after the last update.
                acc = row["new_alignment"] if i == row["arrival_epochs"] else {}
                yield {
                    **info,
                    "period": row["period"],
                    "epoch": i,
                    "loss": loss,
                    "slot_acc": acc.get("acc"),
                    "exact": acc.get("exact"),
                }


def check(ds, arm, p, old, end, log, steps, updates, alignment=None, lr=1e-4):
    ids = address(0, end).numpy().astype(int) + np.arange(4) * 256
    touched = np.unique(ids[old:])
    overlap = np.isin(ids[:old], touched).any(1)
    assert log["touched"] == log["changed"] == len(touched)
    assert log["steps"] == steps and log["old_sharing"] == overlap.sum()
    assert log["old_items"] == old and log["max_change"] > 0
    assert log["fixed_errors"] == log["semantic_errors"] == log["inactive_errors"] == 0
    updates.append(
        {
            "dataset": ds,
            "model": arm,
            "period": p,
            "items": end - old,
            "lr": lr,
            "epochs": Plan(arm).epochs,
            "item_visits": (end - old) * Plan(arm).epochs,
            **log,
            "slot_acc": alignment["acc"] if alignment else None,
            "exact": alignment["exact"] if alignment else None,
        }
    )


def check_p1(ds, arm, control, old, end):
    """Before the first REC update the two branches may differ only on incoming rows."""

    def state(folder):
        return torch.load(folder / "p1.pt", map_location="cpu", weights_only=True)

    ref = state((BASE if control == "history" else ROOT) / ds / control)
    actual = state(ROOT / ds / arm)
    assert actual.keys() == ref.keys()
    touched = torch.unique(address(old, end).long() + torch.arange(4, 8) * 256)
    for key, x in actual.items():
        if key == "t5.embed_tokens.weight":
            assert torch.equal((x != ref[key]).any(1).nonzero().flatten(), touched)
        else:
            assert torch.equal(x, ref[key])


def overlap(y, visible, old, end):
    # For each positional address row, first new item to touch it this period.
    ids = address(0, end).numpy().astype(int) + np.arange(4) * 256
    first = np.full(1024, end)
    np.minimum.at(first, ids[old:], np.arange(old, end)[:, None])
    prior = y < old
    matched = first[ids[y[prior]]] < visible[prior, None]
    return {
        "old_events": int(prior.sum()),
        "with_shared_row": int(matched.any(1).sum()),
        "all_four_shared": int(matched.all(1).sum()),
    }


def dataset(ds, rows, pairs, updates, sharing):
    root = Path("cache") / ds
    meta = json.loads((root / "meta.json").read_text())
    limits = [s["items"] for s in meta["periods"]]
    w = meta["window"]
    stages = []
    for p, stops in enumerate(arrivals(ds), 1):
        old, end = limits[p - 1 : p + 1]
        y, visible, user = np.loadtxt(
            root / f"{p}.tsv", dtype=np.int64, usecols=(w, w + 1, w + 2), unpack=True
        )
        assert np.all(y < visible) and len(y) == meta["periods"][p]["targets"]
        plan = list(schedule(old, end, stops, visible))
        sharing.append({"dataset": ds, "period": p, **overlap(y, visible, old, end)})
        if p == 1:
            for arm, control in MATCHED:
                check_p1(ds, arm, control, old, end)
        d = {
            "new": y >= old,
            "target": y,
            "user": user,
            "item": baseline(ds, p, "item"),
            "atomic-rec": baseline(ds, p, "atomic-rec"),
        }
        for folder, arms in [(BASE, RATES), (ROOT, ARMS)]:
            for name in arms:
                d[name] = verify(
                    ds, p, old, end, plan, folder, name, y, visible, updates
                )
        stages.append(d)
    pool = {k: np.concatenate([d[k] for d in stages]) for k in stages[0]}
    for p, d in zip([1, 2, 3, "pool"], [*stages, pool], strict=True):
        for group, mask in groups(d):
            sub = {"dataset": ds, "period": p, "group": group}
            target = d["target"][mask]
            for name in ["atomic-rec", "item", *RATES, *ARMS]:
                r = d[name][mask]
                rows.append(
                    {
                        **sub,
                        "model": name,
                        **metrics(r),
                        "hits100": int((r <= 100).sum()),
                        "distinct_hits": len(np.unique(target[r <= 10])),
                    }
                )
            for name, control in PAIRS:
                x, z = d[name][mask], d[control][mask]
                delta, lo, hi = paired(x, z, d["user"][mask])
                _, ilo, ihi = paired(x, z, target)
                lost = (x > 10) & (z <= 10)
                gained = (x <= 10) & (z > 10)
                pairs.append(
                    {
                        **sub,
                        "model": name,
                        "control": control,
                        "n": len(x),
                        "ndcg_delta_pp": delta,
                        "lower95_pp": lo,
                        "upper95_pp": hi,
                        "item_lower95_pp": ilo,
                        "item_upper95_pp": ihi,
                        "lost_top10": int(lost.sum()),
                        "gained_top10": int(gained.sum()),
                        "improved_rank": int((x < z).sum()),
                        "worsened_rank": int((x > z).sum()),
                    }
                )


def validate_curve(path, epochs):
    with path.open() as stream:
        curve = list(csv.DictReader(stream))
    lookup = {(r["dataset"], int(r["epoch"])): r for r in curve}
    assert len(lookup) == len(curve) == 62
    for ds in ["beauty", "mind"]:
        for i in range(31):
            r = lookup[ds, i]
            assert int(r["steps"]) == i * (
                (int(r["items"]) + CONFIG["batch"] - 1) // CONFIG["batch"]
            )
            assert np.isfinite(float(r["eval_ce"]))
    for row in epochs:
        if row["period"] == 0:
            ref = lookup[row["dataset"], row["epoch"]]
            assert (
                float(ref["slot_acc"]) == row["slot_acc"]
                and int(ref["exact"]) == row["exact"]
            )


def comparison(rows):
    """Use the matching Atomic ID denominator for each period."""
    scores = {(r["dataset"], str(r["period"]), r["model"], r["group"]): r for r in rows}
    assert len(scores) == len(rows)
    labels = {"atomic-rec": "Atomic ID", "item": "4+4 Item CE"}
    lines = [
        "# 四层推荐的分期结果",
        "",
        "按首次入库期区分新品和旧商品。合并按正例加权。相对变化按整体 NDCG@10 计算。前十命中按正例次数计。各组配置见[实验报告](../../ADDRESS_EPOCHS.md)。",
    ]
    for ds, title in [("mind", "MIND"), ("beauty", "Beauty")]:
        for period in ("pool", "1", "2", "3"):
            heading = "三期合并" if period == "pool" else f"P{period}"
            ref = scores[ds, period, "atomic-rec", "all"]["ndcg10"]
            lines.extend(
                [
                    "",
                    f"## {title} · {heading}",
                    "",
                    "| 设置 | 新品前十命中 | 旧商品前十命中 | 新品 NDCG@10 | 旧商品 NDCG@10 | 整体 NDCG@10 | 相对 Atomic ID |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for name in [*labels, *RATES, *ARMS]:
                new, old, total = [
                    scores[ds, period, name, g] for g in ("new", "old", "all")
                ]
                assert new["n"] + old["n"] == total["n"]
                delta = (
                    "—"
                    if name == "atomic-rec"
                    else f"{(total['ndcg10'] / ref - 1) * 100:+.2f}%"
                )
                lines.append(
                    f"| {labels.get(name, name)} | {new['hits']:,} / {new['n']:,} | {old['hits']:,} / {old['n']:,} | "
                    f"{new['ndcg10']:.8f} | {old['ndcg10']:.8f} | {total['ndcg10']:.8f} | {delta} |"
                )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("results/address"))
    out = ap.parse_args().output
    rows, pairs, updates, audit, sharing = [], [], [], [], []
    for ds in ["beauty", "mind"]:
        dataset(ds, rows, pairs, updates, sharing)
        audit.extend(
            replay(
                ds,
                base=ROOT,
                rates=ARMS,
                include_seeds=False,
                baselines=("atomic-rec", "item"),
            )
        )
    epochs = [row for ds in ("beauty", "mind") for row in trace_rows(ds)]
    if (out / "history_curve.csv").exists():
        validate_curve(out / "history_curve.csv", epochs)
    for file, values in [
        ("metrics", rows),
        ("paired", pairs),
        ("updates", updates),
        ("audit", audit),
        ("sharing", sharing),
        ("epochs", epochs),
    ]:
        export(out / f"{file}.csv", values)
    (out / "comparison.md").write_text(comparison(rows))
    print(
        "Verified",
        sum(v["checked"] for v in audit),
        "ranks in",
        len(audit),
        "checkpoints",
    )
