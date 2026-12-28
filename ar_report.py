"""Full-catalog REC controls and truncated beam ranks, restricted to top-ten metrics."""

import argparse
import json
from pathlib import Path

import numpy as np

from ar_train import MODES, ROOT
from arrival_report import baseline
from four_report import export
from multitask import OUT, collision_suffix
from rec_report import CONFIG, metrics
from report import paired
from run import best_rqvae
from suffix_report import categories

WIDTHS = (20, 50)
CONTROLS = ("atomic-rec", "item", "rq4plus1", "parallel-token")
PAIRS = [("dual50", "serial50"), ("dual50", "dual20"), ("serial50", "serial20")]
for name in ("dual50", "serial50"):
    PAIRS.extend((name, c) for c in (*CONTROLS, name + "-sid"))


def summarize(ds, tables):
    base = Path("cache") / ds
    meta = json.loads((base / "meta.json").read_text())
    w = meta["window"]
    raw, _ = best_rqvae(base, [s["items"] for s in meta["periods"]], "loss")
    rq = [bytes(c) for c in raw[:, :4].tolist()]
    suffix = collision_suffix(raw[:, :4])[:, 4].numpy()
    q = json.loads(
        (OUT / ds / str(CONFIG["seed"]) / "rq4plus1/p1-base.json").read_text()
    )["quantizer"]
    for name in (*MODES, "parallel-token"):
        rec = json.loads((ROOT / ds / name / "trained.json").read_text())
        cfg = rec["config"]
        assert (
            rec["source"] == q
            and cfg["alignment_weight"] == 0
            and cfg["objective"] == "token"
        )
        assert cfg["layers"] == 4 and all(cfg[k] == v for k, v in CONFIG.items())
        assert cfg.get("mode", "parallel-token") == name
        for p, row in enumerate(rec["stages"], 1):
            if name == "parallel-token":
                row = row["train"]
            assert row["targets"] == meta["periods"][p - 1]["targets"]
            assert (
                len(row["losses"]) == (3 if p == 1 else 1)
                and np.isfinite(row["losses"]).all()
            )
            tables["training"].append(
                {"dataset": ds, "model": name, "before_period": p, **row}
            )
    periods = []
    for p in (1, 2, 3):
        old = meta["periods"][p - 1]["items"]
        y, visible, user = np.loadtxt(
            base / f"{p}.tsv", dtype=np.int64, usecols=[w, w + 1, w + 2], unpack=True
        )
        d = {"target": y, "user": user, "new": y >= old}
        d["category"] = categories(rq, suffix, y, visible)
        assert np.all(y < visible)
        for name in CONTROLS:
            if name == "parallel-token":
                folder = ROOT / ds / name
                r = np.load(folder / f"p{p}.npy")
                ref = json.loads((folder / "trained.json").read_text())["stages"][p - 1]
                assert metrics(r) == ref["all"]
            else:
                r = baseline(ds, p, name)
            assert np.all((r >= 1) & (r <= visible))
            d[name] = np.minimum(r, 11)
        for model in MODES:
            for width in WIDTHS:
                name = model + str(width)
                result = np.load(ROOT / ds / model / f"p{p}-b{width}.npy").astype(
                    np.int64
                )
                assert result.shape == (len(y), 6)
                assert ((result[:, :2] >= 1) & (result[:, :2] <= 11)).all()
                assert (
                    np.isin(result[:, 2:], [0, 1]).all()
                    and (np.diff(result[:, 2:], axis=1) <= 0).all()
                )
                assert not ((result[:, :2] <= 10) & (result[:, 5:] == 0)).any()
                d[name], d[name + "-sid"], d[name + "-alive"] = (
                    result[:, 0],
                    result[:, 1],
                    result[:, 2:],
                )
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
            if not isinstance(mask, slice) and not mask.any():
                continue
            base_row = {"dataset": ds, "period": p, "group": g}
            y = d["target"][mask]
            for name in [
                *CONTROLS,
                *[m + str(b) + s for m in MODES for b in WIDTHS for s in ("", "-sid")],
            ]:
                r = d[name][mask]
                scores = metrics(r)
                del scores["recall100"]
                tables["metrics"].append(
                    {
                        **base_row,
                        "model": name,
                        **scores,
                        "distinct_hits": len(np.unique(y[r <= 10])),
                    }
                )
                if name + "-alive" in d:
                    path = d[name + "-alive"][mask]
                    tables["prefix"].append(
                        {
                            **base_row,
                            "model": name,
                            "n": len(r),
                            **{
                                f"depth{i + 1}": int(n)
                                for i, n in enumerate(path.sum(0))
                            },
                            "top10": int((r <= 10).sum()),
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
                        **base_row,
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("results/ar"))
    args = ap.parse_args()
    tables = {k: [] for k in ("metrics", "prefix", "training", "paired")}
    for ds in ("mind", "beauty"):
        summarize(ds, tables)
    for name, rows in tables.items():
        export(args.output / f"{name}.csv", rows)
        print(name, len(rows))
