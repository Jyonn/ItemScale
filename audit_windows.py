"""Cross-check aggregates against the fixed rolling baseline. No raw events required."""

import csv
import math
from pathlib import Path

ROOT = Path("results")


def read(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def audit(ds):
    def subset(name):
        return [r for r in read("windows/" + name) if r["dataset"] == ds]

    cohorts = subset("cohorts")
    totals = subset("overview")
    previous = 0
    patterns = subset("activity")
    for stage in totals:
        period = stage["period"]
        assert int(stage["catalog"]) == previous + int(stage["added"])
        previous = int(stage["catalog"])
        active_rows = [r for r in patterns if period in r["active_in"].split("+")]
        for k, k2 in [("users", "users"), ("items", "active")]:
            assert sum(int(r[k]) for r in active_rows) == int(stage[k2])
    assert previous == sum(int(r["items"]) for r in patterns)
    assert int(totals[-1]["targets"]) == sum(int(r["p3_targets"]) for r in patterns)
    checked = 0
    for b in read(f"2026/{ds}-metrics"):
        if b["strategy"] not in ["base", "ft"]:
            continue
        model = b["model"]
        groups = {
            r["group"]: r
            for r in cohorts
            if r["model"] == model and r["period"] == "P" + b["period"]
        }
        for g in ["all", "new"]:
            for key, k2 in [
                ("n", "targets"),
                ("hits", "hits"),
                ("ndcg10", "rolling_ndcg10"),
            ]:
                assert math.isclose(float(b[f"{g}_{key}"]), float(groups[g][k2]))
        parts = [
            r
            for k, r in groups.items()
            if k in ("new", "old_unseen", "old_no_label", "seen_recent", "seen_earlier")
        ]
        for col in (
            "targets",
            "hits",
            "hit_items",
            "distinct_targets",
            "contribution_pp",
        ):
            assert math.isclose(
                float(groups["all"][col] or 0),
                sum(float(r[col] or 0) for r in parts),
                abs_tol=1e-9,
            )
        if model != "atomic":
            for col in ("targets", "hits", "hit_items"):
                assert int(groups["new"][col]) == sum(
                    int(r[col]) for g, r in groups.items() if g.startswith(model + "_")
                )
        checked += 1
    assert checked == 9
    print(ds, "OK", checked, "rolling checkpoints")


if __name__ == "__main__":
    for ds in ("mind", "beauty"):
        audit(ds)
