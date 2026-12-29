"""Student entry point. Keep published results immutable and runs isolated."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "results/period"
DATASETS = ("mind", "beauty")
SEEDS = tuple(range(2026, 2031))
LABELS = {"atomic-rec": "Atomic ID", "item": "4+4", "rq4plus1": "4+1"}
FILES = {
    "beauty": ["Amazon/reviews_Beauty_5.json.gz", "Amazon/meta_Beauty.json.gz"],
    "mind": ["MIND/train/behaviors.tsv", "MIND/train/news.tsv"],
}


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def raw(ds, download=False):
    from period_split import digest
    from prepare import DATA

    sums = {
        line.split()[1]: line.split()[0]
        for line in Path("SHA256SUMS").read_text().splitlines()
    }
    for key in FILES[ds]:
        path = DATA / key
        if download and not path.exists():
            url = (
                f"https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/{path.name}"
                if ds == "beauty"
                else f"https://huggingface.co/datasets/huyva/MIND-small/resolve/main/train/{path.name}?download=true"
            )
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(path.suffix + ".part")
            subprocess.run(
                ["curl", "--fail", "--location", "--retry", "3", url, "-o", str(tmp)],
                check=True,
            )
            if digest(tmp) != sums[key]:
                raise ValueError(
                    f"Unexpected download hash for {tmp}. Check the source and file version."
                )
            tmp.replace(path)
        if not path.is_file() or digest(path) != sums[key]:
            raise ValueError(
                f"Missing or incorrect {path}. See docs/setup/README.md and SHA256SUMS."
            )
        print("Verified", path, flush=True)


def verify():
    """Recompute table means, dispersion and selected epochs without importing torch."""
    config = json.loads((ROOT / "results/llama3-loss/config.json").read_text())[
        "quantizers"
    ]
    for ds in DATASETS:
        data = (ROOT / "artifacts" / f"{ds}.rq4").read_bytes()
        sha = hashlib.sha256()
        for i in range(0, len(data), 4):
            x = ((i // 4) * 2654435761) % 2**32
            sha.update(data[i : i + 4] + (x ^ (x >> 16)).to_bytes(4, "big"))
        assert sha.hexdigest() == config[ds]["rqvae-loss"]["code_sha256"], ds

    def key(r):
        return r["dataset"], r["model"], r["seed"], r["period"], r["method"]

    curves = defaultdict(list)
    for row in read_csv(REFERENCE / "curves.csv"):
        curves[key(row)].append(row)
    train = read_csv(REFERENCE / "training.csv")
    expected = {
        (ds, m, str(s), p, method)
        for ds in DATASETS
        for m in LABELS
        for s in SEEDS
        for p, method in (
            ("1", "base"),
            ("2", "ft"),
            ("2", "retrain"),
            ("3", "ft"),
            ("3", "retrain"),
        )
    }
    assert len(train) == len(expected) and expected == set(curves) == {
        key(r) for r in train
    }
    for row in train:
        seq = curves[key(row)]
        ft = row["method"] == "ft"
        assert [int(r["epoch"]) for r in seq] == list(
            range(0 if ft else 1, int(row["epochs"]) + 1)
        )
        best = max(seq, key=lambda r: float(r["ndcg10"]))
        assert (
            best["epoch"] == row["best_epoch"] and best["ndcg10"] == row["best_ndcg10"]
        )
        assert (
            int(row["epochs"]) - int(best["epoch"])
            == int(row["patience"])
            == (5 if ft else 10)
        )
        assert sum(int(r["steps"]) for r in seq) == int(row["steps"])
    scores = defaultdict(dict)

    def group(r):
        return r["dataset"], r["period"], r["model"], r["strategy"], r["group"]

    for r in read_csv(REFERENCE / "metrics.csv"):
        bucket = scores[group(r)]
        assert int(r["seed"]) not in bucket
        bucket[int(r["seed"])] = float(r["ndcg10"])
    summary = read_csv(REFERENCE / "summary.csv")
    assert len(summary) == len(scores) == len({group(r) for r in summary})
    for r in summary:
        bucket = scores[group(r)]
        assert sorted(bucket) == list(SEEDS)
        assert math.isclose(
            statistics.mean(bucket.values()), float(r["ndcg10"]), abs_tol=1e-12
        )
        assert math.isclose(
            statistics.stdev(bucket.values()), float(r["sd"]), abs_tol=1e-12
        )
    print(
        "Verified frozen codes,",
        len(train),
        "stages,",
        sum(map(len, curves.values())),
        "epochs and",
        len(summary),
        "NDCG@10 summaries.",
    )
    display(summary)


def display(summary):
    print("dataset period strategy    Atomic ID       4+4       4+1")
    rows = defaultdict(dict)
    for r in summary:
        if r["group"] == "all":
            rows[r["dataset"], r["period"], r["strategy"]][r["model"]] = float(
                r["ndcg10"]
            )
    for (ds, p, method), v in sorted(rows.items()):
        print(f"{ds:7} P{p}     {method:10}", "".join(f"{v[m]:10.6f}" for m in LABELS))


def differences(metrics):
    """Always match an individual run to the same seed in the released table."""

    def key(row):
        return tuple(
            str(row[k]) for k in ("dataset", "period", "model", "seed", "strategy")
        )

    reference = {
        key(r): r for r in read_csv(REFERENCE / "metrics.csv") if r["group"] == "all"
    }
    for row in metrics:
        if row["group"] != "all":
            continue
        original = reference[key(row)]
        assert int(original["n"]) == row["n"]
        yield {
            **{k: row[k] for k in ("dataset", "period", "model", "seed", "strategy")},
            "n": row["n"],
            "ndcg10": row["ndcg10"],
            "reference_ndcg10": float(original["ndcg10"]),
            "delta": row["ndcg10"] - float(original["ndcg10"]),
            "recall10": row["recall10"],
            "reference_recall10": float(original["recall10"]),
        }


def check_cache(ds):
    from period_split import manifest

    rows = manifest(ds)
    reference = [r for r in read_csv(REFERENCE / "splits.csv") if r["dataset"] == ds]
    assert [{k: str(v) for k, v in row.items()} for row in rows] == reference, ds
    meta = json.loads((Path("cache") / ds / "meta.json").read_text())
    expected = json.loads((Path("results/2026") / f"{ds}.json").read_text())
    assert all(expected[k] == v for k, v in meta.items())
    return [p["items"] for p in meta["periods"]]


def prepare(ds):
    from period_split import split
    from prepare import DATA, beauty, build, mind

    raw(ds)
    inputs = mind(DATA / "MIND/train") if ds == "mind" else beauty(DATA / "Amazon")
    build(*inputs, Path("cache") / ds)
    del inputs
    split(ds)
    print(ds, "verified catalog sizes", check_cache(ds))


def smoke(ds, limits):
    import torch

    from multitask import MultiTiger, collision_suffix
    from period_train import validation
    from prepare import WINDOW
    from run import best_rqvae

    codes, _ = best_rqvae(Path("cache") / ds, limits, "loss")
    suffix = collision_suffix(codes[:, :4])
    assert len(suffix.unique(dim=0)) == len(codes)
    torch.manual_seed(2026)
    with (Path("cache") / ds / "1.tsv").open() as f:
        rows = torch.tensor([list(map(int, next(f).split())) for _ in range(4)])
    x = rows[:, :WINDOW]
    y = torch.full_like(x, -1)
    y[torch.arange(len(rows)), (x >= 0).sum(1) - 1] = rows[:, WINDOW]
    for name, c in zip(LABELS, (None, codes, suffix), strict=True):
        model = MultiTiger(
            c, n_items=limits[-1], objective="atomic" if c is None else "item", alpha=0
        )
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss = model.loss(x, y, limits[1])
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        metrics, _ = validation(model, rows, len(rows), limits[1])
        print(
            ds,
            LABELS[name],
            "CPU sanity check (same four examples, not test scores)",
            round(metrics["valid_ce"], 4),
        )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that data and model checks stay enabled")
    os.chdir(ROOT)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action", choices=["verify", "fetch", "prepare", "smoke", "train", "report"]
    )
    ap.add_argument("--dataset", choices=(*DATASETS, "all"), default="beauty")
    ap.add_argument("--seed", choices=(*map(str, SEEDS), "all"), default="2026")
    ap.add_argument("--codes", choices=["frozen", "local"], default="frozen")
    args = ap.parse_args()
    if args.action == "verify":
        verify()
        return
    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    seeds = SEEDS if args.seed == "all" else (int(args.seed),)
    cases = [(ds, seed) for seed in seeds for ds in datasets]
    os.environ["ITEMSCALE_CODE_SOURCE"] = args.codes
    os.environ["ITEMSCALE_PERIOD_ROOT"] = "runs/reproduction"
    if args.action in ("fetch", "prepare"):
        for ds in datasets:
            raw(ds, download=True) if args.action == "fetch" else prepare(ds)
        return

    import torch

    from period_train import MODELS, STAGES, folder, worker
    from run import best_rqvae

    for ds in datasets:
        limits = check_cache(ds)
        if args.action == "smoke":
            smoke(ds, limits)
            continue
        _, q = best_rqvae(Path("cache") / ds, limits, "loss")
        print(ds, args.codes, q, flush=True)
        for seed in seeds:
            for m in MODELS:
                for p, method in STAGES:
                    path = folder(ds, seed, m, p, method) / "result.json"
                    if not path.exists():
                        if args.action == "report":
                            raise FileNotFoundError(f"Training incomplete: {path}")
                        continue
                    prev = json.loads(path.read_text())["source"]
                    if m != "atomic-rec" and prev["code_sha256"] != q["code_sha256"]:
                        raise ValueError(
                            f"Different codebook in {path}. Use a separate checkout."
                        )
    if args.action == "train":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise RuntimeError(
                "Training requires a CUDA GPU with native BF16. Use smoke for CPU checks."
            )
        worker(cases)
    if args.action == "report":
        from four_report import export
        from period_report import report
        from period_shift import drift

        dst = Path("outputs") / f"{args.dataset}-{args.seed}-{args.codes}"
        tables = report(cases, include_fixed=False)
        tables["comparison"] = list(differences(tables["metrics"]))
        tables["drift"] = [r for ds in datasets for r in drift(ds)]
        for name, rows in tables.items():
            if rows:
                export(dst / f"{name}.csv", rows)
        display(tables["summary"])
        print("Audited", len(tables["training"]), "stages. Results:", dst)


if __name__ == "__main__":
    main()
