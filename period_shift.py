"""Measure within-period target drift before interpreting validation gains."""

import argparse
import json
from pathlib import Path

import numpy as np

from four_report import export
from period_split import manifest
from prepare import WINDOW


def drift(ds):
    root = Path("cache") / ds
    meta = json.loads((root / "meta.json").read_text())
    catalog = [
        json.loads(line)[0]
        for line in (root / "catalog.jsonl").read_text().splitlines()
    ]
    for r in manifest(ds):
        p, k = r["period"], r["valid"]
        y, visible = np.loadtxt(
            root / f"{p}.tsv", dtype=np.int64, usecols=(WINDOW, WINDOW + 1), unpack=True
        )
        start = meta["periods"][p - 1]["items"]
        held = y[k:]

        def hot(block):
            freq = np.bincount(block, minlength=len(catalog))
            return np.argsort(-freq, kind="stable")[:10]

        a, b = hot(y[:k]), hot(held)
        yield {
            "dataset": ds,
            "period": p,
            "valid_top": catalog[a[0]],
            "valid_top_in_valid": int((y[:k] == a[0]).sum()),
            "valid_top_in_test": int((held == a[0]).sum()),
            "test_top": catalog[b[0]],
            "test_top_in_valid": int((y[:k] == b[0]).sum()),
            "test_top_in_test": int((held == b[0]).sum()),
            "top10_overlap": len(set(a) & set(b)),
            "valid_top10_share_valid": np.isin(y[:k], a).mean(),
            "valid_top10_share_test": np.isin(held, a).mean(),
            "valid_new": float((y[:k] >= start).mean()),
            "test_new": float((held >= start).mean()),
            "test_admitted_after_validation": float((held >= visible[k - 1]).mean()),
        }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("results/period"))
    args = ap.parse_args()
    export(
        args.output / "drift.csv",
        [row for ds in ("mind", "beauty") for row in drift(ds)],
    )
