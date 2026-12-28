"""Separate the two score components without updating weights or changing inputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from model import ParallelTiger
from rec_report import CONFIG, RUN, metrics
from report import paired
from run import best_rqvae


def part(logits, table, start):
    total = logits[:, start].index_select(1, table[:, start])
    for j in range(start + 1, start + 4):
        total += logits[:, j].index_select(1, table[:, j])
    return total


def get_rank(scores, labels, ids, visible):
    target = scores.gather(1, labels[:, None])
    tied = (scores == target) & visible
    first = 1 + ((scores > target) & visible).sum(1)
    rank = first + (tied & (ids < labels[:, None])).sum(1)
    return rank, first, first + tied.sum(1) - 1


@torch.inference_mode()
def score(ds, metric):
    root = Path("cache") / ds
    meta = json.loads((root / "meta.json").read_text())
    w = meta["window"]
    limits = [p["items"] for p in meta["periods"]]
    codes, src = best_rqvae(root, limits, metric)
    base = RUN / ds / str(CONFIG["seed"])
    folder = base / f"rqvae-{metric}"
    model = (
        ParallelTiger(codes, n_items=limits[-1], width=CONFIG["width"]).cuda().eval()
    )
    for p, ckpt in enumerate(["M.pt", "M1.pt", "M2.pt"], 1):
        old, end = limits[p - 1 : p + 1]
        key = f"p{p}-" + ("base" if p == 1 else "ft")
        assert src == json.loads((folder / f"{key}.json").read_text())["quantizer"]
        model.load_state_dict(
            torch.load(folder / ckpt, weights_only=True, map_location="cpu")
        )
        rows = torch.from_numpy(np.loadtxt(root / f"{p}.tsv", dtype=np.int64)).cuda()
        ids = torch.arange(end, device="cuda")[None, :]
        table = model.codes[:end].long()
        output = []
        for batch in rows.split(CONFIG["batch"]):
            x = batch[:, :w]
            last = (x >= 0).sum(1) - 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model(x)[torch.arange(len(batch), device="cuda"), last]
                logits = model.project(h).float()
            visible = ids < batch[:, w + 1, None]

            sem, addr = part(logits, table, 0), part(logits, table, 4)
            ranks = []
            for scores in [sem, addr, model.scores(logits, 0, end)]:
                ranks.extend(get_rank(scores, batch[:, w], ids, visible))
            output.append(torch.stack(ranks, dim=1))
        values = torch.cat(output).cpu().numpy()
        np.testing.assert_array_equal(values[:, 6], np.load(folder / f"{key}.npy"))
        print(ds, metric, p, "matched", len(rows), flush=True)
        yield {
            "semantic": values[:, 0],
            "address": values[:, 3],
            "both": values[:, 6],
            "target": rows[:, w].cpu().numpy(),
            "new": (rows[:, w] >= old).cpu().numpy(),
            "user": rows[:, w + 2].cpu().numpy(),
            "atomic": np.load(base / "atomic" / f"{key}.npy"),
            **{
                name + suf: values[:, 3 * i + j]
                for i, name in enumerate(["semantic", "address", "both"])
                for j, suf in [(1, "_best"), (2, "_worst")]
            },
        }


def summarize(ds, metric):
    parts = list(score(ds, metric))
    pooled = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    for p, d in zip([1, 2, 3, "pool"], [*parts, pooled]):
        for group, mask in [
            ("all", slice(None)),
            ("old", ~d["new"]),
            ("new", d["new"]),
        ]:
            for name in ["semantic", "address", "both", "atomic"]:
                rank = d[name][mask]
                delta, low, high = paired(d["both"][mask], rank, d["user"][mask])
                counts = np.unique(d["target"][mask][rank <= 10], return_counts=True)[1]
                low_hits = high_hits = None
                if name != "atomic":
                    low_hits = int((d[name + "_worst"][mask] <= 10).sum())
                    high_hits = int((d[name + "_best"][mask] <= 10).sum())
                    assert low_hits <= int((rank <= 10).sum()) <= high_hits
                yield {
                    "dataset": ds,
                    "checkpoint": metric,
                    "period": p,
                    "group": group,
                    "score": name,
                    **metrics(rank),
                    "distinct_hit_items": len(counts),
                    "max_hits_per_item": int(counts.max(initial=0)),
                    "hits_worst_tie": low_hits,
                    "hits_best_tie": high_hits,
                    "both_minus_score_pp": delta,
                    "lower95_pp": low,
                    "upper95_pp": high,
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/score-parts.csv"))
    out = parser.parse_args().output
    rows = [
        r
        for ds in ["mind", "beauty"]
        for metric in ["loss", "coll"]
        for r in summarize(ds, metric)
    ]
    with out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
