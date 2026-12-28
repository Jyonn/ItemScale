"""Offline verification for the committed, aggregate-only experiment files."""

import csv
import json
import math
from pathlib import Path


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def audit(root, ds):
    meta = json.loads((root / f"{ds}.json").read_text())
    stages = meta["periods"]
    assert all(x["positives"] == x["targets"] + x["skipped"] for x in stages)
    for log in meta["coding"].values():
        old = 0
        for p, entry in enumerate(log):
            assert entry["n"] == stages[p]["items"] == old + entry["added"]
            assert entry["bytes"] == 8 * entry["n"]
            assert 0 <= entry["semantic_shared"] <= 1
            old = entry["n"]
    rows = csv_rows(root / f"{ds}-metrics.csv")
    scores = {}
    for r in rows:
        p = int(r["period"])
        mode = r["strategy"]
        assert (
            int(r["all_n"]) == stages[p]["targets"] == int(r["new_n"]) + int(r["old_n"])
        )
        assert int(r["all_hits"]) == int(r["new_hits"]) + int(r["old_hits"])
        expected = {
            "base": stages[0]["targets"],
            "frozen": 0,
            "ft": stages[p - 1]["targets"],
            "retrain": sum(stage["targets"] for stage in stages[:p]),
        }
        assert int(r["train_targets"]) == expected[mode]
        for g in ("new", "old", "all"):
            assert (
                0
                <= float(r[g + "_ndcg10"])
                <= float(r[g + "_recall10"])
                <= float(r[g + "_recall100"])
                <= 1
            )
            assert math.isclose(
                float(r[g + "_recall10"]), int(r[g + "_hits"]) / int(r[g + "_n"])
            )
        assert math.isclose(
            float(r["all_ndcg10"]) * int(r["all_n"]),
            sum(float(r[g + "_ndcg10"]) * int(r[g + "_n"]) for g in ("old", "new")),
        )
        scores[r["model"], p, mode] = float(r["all_ndcg10"])
    assert len(scores) == len(rows) == 21
    pairs = csv_rows(root / f"{ds}-paired.csv")
    assert len(pairs) == 12
    for r in pairs:
        m, p = r["model"], int(r["period"])
        delta = (scores[m, p, "ft"] - scores[m, p, r["control"]]) * 100
        assert abs(delta - float(r["ft_minus_control_pp"])) < 0.000006
        assert float(r["lower95"]) <= delta <= float(r["upper95"])
    print(ds, "OK", len(rows), "models/windows", len(pairs), "contrasts")


if __name__ == "__main__":
    for dataset in ("mind", "beauty"):
        audit(Path("results/2026"), dataset)
