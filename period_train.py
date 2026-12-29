"""Rolling REC with a timestamp-disjoint validation prefix for each test period."""

import fcntl
import json
import math
import os
import time
from itertools import count
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from mind_seeds import MODELS as BASELINES
from mind_seeds import SEEDS
from multitask import setup
from period_split import ROOT, digest, manifest
from prepare import WINDOW as W
from rec_report import metrics
from run import evaluate, read_data, sync

MODELS = ("rq4plus1", *BASELINES)
CASES = [(ds, seed) for seed in SEEDS for ds in ("mind", "beauty")]
STAGES = ((1, "base"), (2, "ft"), (2, "retrain"), (3, "ft"), (3, "retrain"))


def folder(ds, seed, name, p, method):
    root = ROOT / "local" if os.getenv("ITEMSCALE_CODE_SOURCE") == "local" else ROOT
    return root / ds / str(seed) / name / f"p{p}-{method}"


def prior(ds, seed, name, p):
    return folder(ds, seed, name, p - 1, "base" if p == 2 else "ft")


def training_set(train, limits, p, method):
    if (p, method) not in STAGES:
        raise ValueError("unexpected stage")
    data = torch.cat(train[:p]) if method == "retrain" else train[p - 1]
    assert int(data.max()) < limits[p - 1]
    return data


@torch.inference_mode()
def validation(model, data, batch, end):
    model.eval()
    ranks = []
    losses = []
    ids = torch.arange(end, device=data.device)
    for d in data.split(batch):
        x = d[:, :W]
        y = d[:, W : W + 1]
        visible = d[:, W + 1 : W + 2]
        last = (x >= 0).sum(1) - 1
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            h = model(x)[torch.arange(len(d), device=d.device), last]
            logits = model.project(h, end).float()
        scores = model.scores(logits, 0, end).masked_fill(ids >= visible, -torch.inf)
        gold = scores.gather(1, y)
        ranks.append(1 + ((scores > gold) | ((scores == gold) & (ids < y))).sum(1))
        losses.append(F.cross_entropy(scores, y.flatten(), reduction="none"))
    r = torch.cat(ranks).cpu().numpy()
    loss = torch.cat(losses).mean().item()
    assert math.isfinite(loss) and np.all(r <= data[:, W + 1].cpu().numpy())
    return {"valid_ce": loss, **metrics(r)}, r


def select(model, train, valid, limit, end, batch, lr, seed, ft, dst):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    patience = 5 if ft else 10
    best = -math.inf
    best_epoch = None
    history = []
    with (dst / "curve.jsonl").open("w") as log:
        for epoch in count(0 if ft else 1):
            sync(train.device)
            start = time.monotonic()
            losses = []
            if epoch:
                model.train()
                for idx in torch.randperm(len(train), device=train.device).split(batch):
                    x, y = train[idx].split(W, 1)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=x.is_cuda
                    ):
                        loss = model.loss(x, y, limit)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    losses.append(loss.detach())
            train_ce = torch.stack(losses).mean().item() if losses else None
            if train_ce is not None and not math.isfinite(train_ce):
                raise RuntimeError("training diverged")
            stop = time.monotonic()
            result, ranks = validation(model, valid, batch, end)
            row = {
                "epoch": epoch,
                "steps": len(losses),
                "train_ce": train_ce,
                "train_s": stop - start,
                "valid_s": time.monotonic() - stop,
                **result,
            }
            if row["ndcg10"] > best:
                best, best_epoch = row["ndcg10"], epoch
                torch.save(model.state_dict(), dst / "best.pt")
                np.save(dst / "valid.npy", ranks)
            history.append(row)
            print(json.dumps(row), file=log, flush=True)
            print(dst, epoch, train_ce, row["ndcg10"], "best", best_epoch, flush=True)
            if epoch - best_epoch >= patience:
                break
    model.load_state_dict(
        torch.load(dst / "best.pt", map_location="cpu", weights_only=True)
    )
    return {
        "best_epoch": best_epoch,
        "best_ndcg10": best,
        "epochs": epoch,
        "patience": patience,
        "steps": sum(r["steps"] for r in history),
    }


def stage(ds, seed, name, p, method, data, split):
    train, windows, limits = data
    dst = folder(ds, seed, name, p, method)
    cfg, source, fresh = setup(ds, name, limits)
    cfg.seed = seed
    model = fresh()
    init = digest_init = None
    ft = method == "ft"
    if ft:
        init = prior(ds, seed, name, p) / "best.pt"
        digest_init = digest(init)
        model.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
    rows = training_set(train, limits, p, method)
    cut = split["valid"]
    assert split["period"] == p and len(windows[p]) == split["n"]
    valid, test = windows[p][:cut], windows[p][cut:]
    assert len(test) == split["test"] and valid[-1, W + 3] != test[0, W + 3]
    old, end = limits[p - 1 : p + 1]
    lr = cfg.ft_lr if ft else cfg.lr
    rng = seed + p if ft else seed
    print("START", dst, len(rows), cut, len(test), flush=True)
    info = select(model, rows, valid, old, end, cfg.batch, lr, rng, ft, dst)
    assert model.aux_step == 0
    scores = evaluate(model, test, old, end, cfg.batch, dst / "test.npy")
    skip = None
    if ft:
        model.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
        skip = evaluate(model, test, old, end, cfg.batch, dst / "skip.npy")
        if info["best_epoch"] == 0:
            assert np.array_equal(np.load(dst / "skip.npy"), np.load(dst / "test.npy"))
    result = {
        "dataset": ds,
        "seed": seed,
        "model": name,
        "period": p,
        "method": method,
        "split": split,
        "source": source,
        "init_sha": digest_init,
        "best_sha": digest(dst / "best.pt"),
        "lr": lr,
        "batch": cfg.batch,
        "layers": cfg.layers,
        "width": cfg.width,
        "train_limit": old,
        "train_targets": int((rows[:, W:] >= 0).sum()),
        "train_rows": len(rows),
        "rng": rng,
        **info,
        "test": scores,
        "skip": skip,
    }
    tmp = dst / "result.tmp"
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(dst / "result.json")
    print("DONE", dst, info, scores["all"], flush=True)


def worker(cases=CASES):
    # Workers claim a stage at a time. A completed parent is immutable.
    current = None
    while True:
        claimed = False
        for ds, seed in cases:
            for p, method in STAGES:
                for name in MODELS:
                    dst = folder(ds, seed, name, p, method)
                    if (dst / "result.json").exists():
                        continue
                    if (
                        method == "ft"
                        and not (prior(ds, seed, name, p) / "result.json").exists()
                    ):
                        continue
                    dst.mkdir(parents=True, exist_ok=True)
                    with (dst / "lock").open("a") as guard:
                        try:
                            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        if (dst / "result.json").exists():
                            continue
                        if current != ds:
                            splits = manifest(ds)
                            data = read_data(Path("cache") / ds, torch.device("cuda"))
                            current = ds
                        stage(ds, seed, name, p, method, data, splits[p - 1])
                        claimed = True
                    break
                if claimed:
                    break
            if claimed:
                break
        if not claimed:
            break
    print("COMPLETE")


if __name__ == "__main__":
    worker()
