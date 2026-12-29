"""Recover exact event times by replaying the original datasets without modifying caches."""

import hashlib
import itertools
import json
import os
import tempfile
from pathlib import Path

from prepare import DATA, beauty, build, mind

ROOT = Path(os.getenv("ITEMSCALE_PERIOD_ROOT", "runs/period"))


def cutoff(times):
    """Nearest to 20% by eligible event count. Break ties in favor of earlier cuts."""
    if any(a > b for a, b in itertools.pairwise(times)):
        raise ValueError("timestamps out of order")
    return min(
        (k for k in range(1, len(times)) if times[k - 1] < times[k]),
        key=lambda k: (abs(5 * k - len(times)), k),
    )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def split(ds):
    cache = Path("cache") / ds
    dst = ROOT / ds
    dst.mkdir(parents=True, exist_ok=True)
    times = {p: [] for p in (1, 2, 3)}
    raw = mind(DATA / "MIND/train") if ds == "mind" else beauty(DATA / "Amazon")
    with tempfile.TemporaryDirectory(dir=dst) as tmp:
        build(*raw, Path(tmp), timestamps=times)
        files = ["catalog.jsonl", "meta.json", *(f"{i}.tsv" for i in range(4))]
        checks = {f: digest(cache / f) for f in files}
        for f in files:
            assert checks[f] == digest(Path(tmp) / f), f
    rows = []
    for p, ts in times.items():
        k = cutoff(ts)
        row = {
            "dataset": ds,
            "period": p,
            "n": len(ts),
            "valid": k,
            "test": len(ts) - k,
            "first": ts[0].isoformat(),
            "valid_end": ts[k - 1].isoformat(),
            "test_start": ts[k].isoformat(),
            "last": ts[-1].isoformat(),
        }
        print(row, flush=True)
        rows.append(row)
    (dst / "split.json").write_text(
        json.dumps({"periods": rows, "sha256": checks}, indent=2) + "\n"
    )


def manifest(ds):
    meta = json.loads((ROOT / ds / "split.json").read_text())
    for name, sha in meta["sha256"].items():
        assert digest(Path("cache") / ds / name) == sha
    return meta["periods"]


if __name__ == "__main__":
    for ds in ("mind", "beauty"):
        split(ds)
    print("COMPLETE")
