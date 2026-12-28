"""Replay first catalog appearances with strictly causal address-to-semantic updates."""

import argparse
import gzip
import json
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from multitask import OUT, setup
from prepare import DATA, WINDOW
from rec_report import CONFIG, metrics
from run import fit, read_data

BASE = Path("runs/arrival")
RATES = {"history": 0.0, "online": 1e-5, "fast": 1e-4}
INIT_LR = 1e-4


def first_times(ds):
    first = {}

    def add(key, t):
        if key not in first or first[key] > t:
            first[key] = t

    if ds == "mind":
        # All exposed items, irrespective of the click flag.
        with (DATA / "MIND/train/behaviors.tsv").open() as f:
            for line in f:
                _, _, stamp, _, shown = line.split("\t")
                t = datetime.strptime(stamp, "%m/%d/%Y %I:%M:%S %p")
                for item in shown.split():
                    add(item.rsplit("-", 1)[0], t)
    else:
        with gzip.open(DATA / "Amazon/reviews_Beauty_5.json.gz", "rt") as f:
            for line in f:
                row = json.loads(line)
                add(row["asin"], datetime.fromtimestamp(row["unixReviewTime"], UTC))
    return first


def arrivals(ds):
    root = Path("cache") / ds
    meta = json.loads((root / "meta.json").read_text())
    limits = [s["items"] for s in meta["periods"]]
    keys = [json.loads(row)[0] for row in (root / "catalog.jsonl").open()]
    times = first_times(ds)
    assert len(keys) == limits[-1] and len(set(keys)) == len(keys)
    result = []
    for p in [1, 2, 3]:
        cursor = limits[p - 1]
        pairs = [(times[k], k) for k in keys[cursor : limits[p]]]
        assert pairs == sorted(pairs)
        stops = []
        for t, rows in groupby(pairs, key=lambda pair: pair[0]):
            assert sum(str(t.date()) >= date for date in meta["starts"]) == p
            cursor += sum(1 for _ in rows)
            stops.append(cursor)
        assert cursor == limits[p]
        result.append(stops)
    return result


def schedule(start, end, stops, available):
    """Emit one alignment per arrival timestamp, even for slates with no test row."""
    assert np.all(np.diff(available) >= 0)
    assert stops and stops[-1] == end
    cursor = start
    i = 0
    for limit in [start, *stops]:
        assert limit == start or limit > cursor
        j = int(np.searchsorted(available, limit, side="right"))
        assert np.all(available[i:j] == limit)
        yield cursor, limit, i, j
        i = j
        cursor = limit
    assert i == len(available) and cursor == end


def optimizer(model, lr):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, fused=True)


def adapt(model, opt, indices):
    model.train()
    opt.zero_grad(set_to_none=True)
    codes = model.codes[indices]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.codes.is_cuda):
        pred = model.align_logits(codes[:, 4:])
        loss = F.cross_entropy(pred.flatten(0, 1), codes[:, :4].long().flatten())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.detach()


@torch.no_grad()
def rank_block(model, x, limit):
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.codes.is_cuda):
        return model.ranks(x[:, :WINDOW], x[:, WINDOW], x[:, WINDOW + 1], limit)


@torch.no_grad()
def alignment(model, first, end):
    model.eval()
    codes = model.codes[first:end]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.codes.is_cuda):
        pred = torch.cat(
            [model.align_logits(c[:, 4:]).argmax(-1) for c in codes.split(1024)]
        )
    match = pred == codes[:, :4]
    return {"acc": float(match.float().mean()), "exact": int(match.all(1).sum())}


def experiment(ds, arm, stops, train, test, limits, *, address=None):
    dest = (address.root if address else BASE) / ds / arm
    dest.mkdir(parents=True, exist_ok=True)
    opts, src, fresh = setup(ds, "item-align", limits)
    model = fresh()
    # Start with the exact same REC-only checkpoint. The separate ALIGN projection
    # starts as identity and the unused ALIGN marker is already in the checkpoint.
    base = OUT / ds / str(CONFIG["seed"]) / "item"
    assert src == json.loads((base / "p1-base.json").read_text())["quantizer"]
    missing, extra = model.load_state_dict(
        torch.load(base / "M.pt", map_location="cpu", weights_only=True), strict=False
    )
    assert missing == ["align_head.weight"] and not extra
    model.alpha = 0.0  # normal period-end fine-tuning is Item CE only
    if address:
        initial = address.initialize(ds, model, limits[0], opts.batch)
        lr = address.lr
    else:
        torch.manual_seed(2026)
        opt = optimizer(model, INIT_LR)
        for ids in torch.randperm(limits[0], device="cuda").split(opts.batch):
            adapt(model, opt, ids)
        del opt
        lr = RATES[arm]
    logs = []
    for p in (1, 2, 3):
        old, end = limits[p - 1 : p + 1]
        data = test[p]
        visible = data[:, WINDOW + 1].cpu().numpy()
        plan = list(schedule(old, end, stops[p - 1], visible))
        opt = (
            (address.updater(model, lr) if address else optimizer(model, lr))
            if lr
            else None
        )
        torch.manual_seed(10000 + p)
        print(ds, arm, p, len(plan) - 1, "arrival batches", flush=True)
        losses = []
        ranks = []
        for a, b, i, j in plan:
            if b > a and opt is not None:
                if address:
                    losses.extend(address.admit(opt, a, b))
                else:
                    losses.append(adapt(model, opt, slice(a, b)))
            for x in data[i:j].split(opts.batch):
                if len(x):
                    ranks.append(rank_block(model, x, b))
        if address and opt is not None:
            audit = opt.finish(old)
        del opt
        rank = torch.cat(ranks).cpu().numpy()
        assert rank.shape == visible.shape and np.all((rank >= 1) & (rank <= visible))
        new = data[:, WINDOW].cpu().numpy() >= old
        np.save(dest / f"p{p}.npy", rank)
        row = {
            "period": p,
            "arm": arm,
            "dataset": ds,
            "source": src,
            "init_lr": INIT_LR,
            "arrival_lr": lr,
            "old": old,
            "end": end,
            "batches": len(plan) - 1,
            "steps": len(losses),
            "updates": (end - old if lr else 0),
            "mean_step_loss": float(torch.stack(losses).mean()) if losses else None,
            "new_alignment": alignment(model, old, end),
            "all": metrics(rank),
            "new": metrics(rank[new]),
            "existing": metrics(rank[~new]),
        }
        if address:
            row.update(initial=initial, freeze=audit if lr else None)
            epochs = address.epochs if lr else 0
            assert len(losses) == epochs * (len(plan) - 1)
            row["arrival_epochs"] = epochs
            row["item_visits"] = epochs * (end - old)
            row["epoch_loss"] = (
                torch.stack(losses).view(-1, epochs).mean(0).tolist() if lr else []
            )
        assert all(torch.isfinite(t).all().item() for t in model.parameters())
        torch.save(model.state_dict(), dest / f"p{p}.pt")
        if p < 3:
            row["rec_ft"] = fit(
                model,
                train[p],
                end,
                opts.ft_epochs,
                opts.ft_lr,
                opts.batch,
                opts.seed + p + 1,
            )
        logs.append(row)
        print(ds, arm, p, row["all"], row["new"], row["new_alignment"], flush=True)
    (dest / "summary.json").write_text(json.dumps(logs, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", choices=RATES)
    args = ap.parse_args()
    for ds in ["beauty", "mind"]:
        stages = arrivals(ds)
        data = read_data(Path("cache") / ds, torch.device("cuda"))
        for arm in args.arms:
            if not (BASE / ds / arm / "summary.json").exists():
                experiment(ds, arm, stages, *data)
    print("COMPLETE")
