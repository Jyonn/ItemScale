"""Rolling next-item prediction, with frozen, sequential FT and cumulative refits."""

import argparse
import hashlib
import itertools
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from model import ParallelTiger
from prepare import WINDOW as W


def best_rqvae(root, limits, metric):
    """Use the audited frozen RQ-VAE export, keeping the baseline cache intact."""
    from encode import address, invert

    ds = root.name
    mode = os.getenv("ITEMSCALE_CODE_SOURCE", "original")
    if mode not in ("frozen", "local", "original"):
        raise ValueError(f"Unknown code source {mode}")
    reference = Path("results/llama3")
    embedding = json.loads((reference / "embedding.json").read_text())[ds]
    with (root / "catalog.jsonl").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != embedding["catalog_sha"]:
            raise ValueError(
                f"{ds}: catalog contents or item ordering differ from the reference"
            )
    if mode == "frozen":
        if metric != "loss":
            raise ValueError("Released RQ codes are for the loss checkpoint only")
        q = json.loads(Path("results/llama3-loss/config.json").read_text())[
            "quantizers"
        ][ds]["rqvae-loss"]
        raw = np.fromfile(Path("artifacts") / f"{ds}.rq4", dtype=np.uint8)
        semantic = torch.from_numpy(raw.reshape(limits[-1], 4))
        codes = torch.cat([semantic, address(0, limits[-1])], dim=1)
        if hashlib.sha256(codes.numpy().tobytes()).hexdigest() != q["code_sha256"]:
            raise ValueError(
                f"{ds}: reconstructed codes differ from the published checkpoint"
            )
        return codes, q

    from train_codes import health

    folder = Path("runs/llama3") / ds / "rqvae" / "ema-reset"
    summary = json.loads((folder / "done.json").read_text())
    checkpoint = summary["checkpoints"][metric]
    epoch = checkpoint["epoch"]
    expected = {
        "coll": {"mind": 34, "beauty": 43},
        "loss": {"mind": 150, "beauty": 3056},
    }
    if mode == "original":
        assert epoch == expected[metric][ds]
    else:
        assert 1 <= epoch <= summary["stop_epoch"]
    cfg = json.loads((reference / "configs.json").read_text())[f"{ds}-rqvae-ema-reset"]
    assert cfg == summary["config"] and cfg["limits"] == limits
    codes = torch.load(
        folder / f"{metric}-codes.pt", weights_only=True, map_location="cpu"
    )
    assert codes.dtype == torch.uint8 and codes.shape == (limits[-1], 8)
    assert torch.equal(invert(codes[:, 4:]), torch.arange(len(codes)))
    for period, n in zip(["H", "P1", "P2", "P3"], limits, strict=True):
        for k, v in health(codes[:n, :4].numpy()).items():
            np.testing.assert_allclose(
                v, checkpoint["stages"][period]["catalog"][k], rtol=1e-10
            )
    sha = hashlib.sha256(codes.numpy().tobytes()).hexdigest()
    print("Verified RQ-VAE EMA reset best", metric, ds, epoch, sha, flush=True)
    return codes, {
        "epoch": epoch,
        "code_sha256": sha,
        "source": str(folder / f"{metric}-codes.pt"),
    }


def training_rows(data, history=False):
    # MIND H is grouped by user with one next click at each step. Supervise
    # multiple prefixes per forward pass, retaining overlap for long sequences.
    if not history:
        rows = np.full((len(data), 2 * W), -1, dtype=np.int64)
        rows[:, :W] = data[:, :W]
        rows[np.arange(len(data)), W + (data[:, :W] >= 0).sum(1) - 1] = data[:, W]
        return rows
    result = []
    bounds = np.r_[0, np.where(np.diff(data[:, W + 2]))[0] + 1, len(data)]
    for a, b in itertools.pairwise(bounds):
        prev = 0
        while a + prev < b:
            stop = min(prev + (W if prev == 0 else W // 2), b - a)
            count = stop - prev
            x = data[a + stop - 1, :W]
            size = min(stop, W)
            y = np.full(W, -1, dtype=np.int64)
            y[size - count : size] = data[a + prev : a + stop, W]
            result.append(np.concatenate((x, y)))
            prev = stop
    rows = np.stack(result)
    assert np.array_equal(rows[:, W:][rows[:, W:] >= 0], data[:, W])
    return rows


def read_data(root, device):
    train, test = [], []
    meta = json.loads((root / "meta.json").read_text())
    for p, period in enumerate(meta["periods"]):
        arr = np.loadtxt(root / f"{p}.tsv", dtype=np.int64, ndmin=2)
        assert arr.shape == (period["targets"], W + 4)
        assert (arr[:, 0] >= 0).all() and (arr[:, W] < arr[:, W + 1]).all()
        assert (arr[:, :W] < arr[:, W + 1, None]).all()
        assert arr[:, W + 1].max() <= period["items"]
        if p < 3:
            train.append(
                torch.from_numpy(training_rows(arr, p == 0 and root.name == "mind")).to(
                    device
                )
            )
        test.append(torch.from_numpy(arr).to(device) if p else None)
    return train, test, [p["items"] for p in meta["periods"]]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def warmup_cosine(steps, peak, floor, warmup):
    """One rate per optimizer update. Peak on the last warmup step."""
    if not (steps >= 2 and 0 < floor < peak and 0 < warmup < 1):
        raise ValueError("Invalid warmup/cosine parameters")
    n = min(steps - 1, max(1, round(steps * warmup)))
    return [peak * (i / n) for i in range(1, n + 1)] + [
        floor + (peak - floor) * (1 + math.cos(math.pi * i / (steps - n))) / 2
        for i in range(1, steps - n + 1)
    ]


def fit(model, data, limit, epochs, lr, batch, seed, *, schedule=None):
    torch.manual_seed(seed)
    model.train()
    sync(data.device)
    t0 = time.monotonic()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rates = None
    if schedule is not None:
        rates = warmup_cosine(epochs * math.ceil(len(data) / batch), lr, **schedule)
    step = 0
    losses = []
    for _ in range(epochs):
        log = []
        for idx in torch.randperm(len(data), device=data.device).split(batch):
            x, y = data[idx].split(W, 1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=data.is_cuda):
                loss = model.loss(x, y, limit)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if rates is not None:
                opt.param_groups[0]["lr"] = rates[step]
            opt.step()
            step += 1
            log.append(loss.detach())
        losses.append(torch.stack(log).mean().item())
        if not np.isfinite(losses[-1]):
            raise RuntimeError("loss diverged")
        print("epoch", len(losses), losses[-1], flush=True)
    sync(data.device)
    stats = {
        "seconds": time.monotonic() - t0,
        "losses": losses,
        "steps": step,
        "targets": int((data[:, W:] >= 0).sum()),
    }
    if rates is not None:
        assert step == len(rates)
        stats.update(
            first_lr=rates[0],
            peak_lr=max(rates),
            last_lr=rates[-1],
            warmup_steps=rates.index(max(rates)) + 1,
        )
    return stats


@torch.inference_mode()
def evaluate(model, data, old, end, batch, path):
    model.eval()
    ranks = []
    for x in data.split(batch):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=data.is_cuda):
            ranks.append(model.ranks(x[:, :W], x[:, W], x[:, W + 1], end))
    r = torch.cat(ranks).cpu().numpy()
    fresh = (data[:, W] >= old).cpu().numpy()
    assert (r >= 1).all() and (r <= data[:, W + 1].cpu().numpy()).all()
    np.save(path, r)

    def metrics(x):
        if not len(x):
            return {"n": 0}
        return {
            "n": len(x),
            "hits": int((x <= 10).sum()),
            "recall10": float((x <= 10).mean()),
            "ndcg10": float(((x <= 10) / np.log2(1 + x)).mean()),
            "recall100": float((x <= 100).mean()),
        }

    return {"all": metrics(r), "new": metrics(r[fresh]), "old": metrics(r[~fresh])}


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path("cache") / args.dataset
    train, test, limits = read_data(root, device)
    for variant in args.models:
        run_variant(args, variant, train, test, limits, root, device)


def run_variant(args, variant, train, test, limits, root, device):
    codes = source = None
    if variant in ("rqvae-coll", "rqvae-loss"):
        codes, source = best_rqvae(root, limits, variant.removeprefix("rqvae-"))
    elif variant != "atomic":
        codes = torch.load(root / f"{variant}.pt", weights_only=True)

    def fresh():
        torch.manual_seed(args.seed)
        return ParallelTiger(
            codes,
            n_items=limits[-1],
            width=args.width,
            layers=getattr(args, "layers", 2),
        ).to(device)

    rolling(args, variant, train, test, limits, device, fresh, source)


def rolling(args, variant, train, test, limits, device, fresh, source):
    out = Path(args.out) / args.dataset / str(args.seed) / variant
    out.mkdir(parents=True, exist_ok=True)

    def measure(model, stage, strategy, stats):
        key = f"p{stage}-{strategy}"
        scores = evaluate(
            model,
            test[stage],
            limits[stage - 1],
            limits[stage],
            args.batch,
            out / f"{key}.npy",
        )
        report = dict(
            config=vars(args),
            model=variant,
            period=stage,
            strategy=strategy,
            parameters=sum(p.numel() for p in model.parameters()),
            train=stats,
            **scores,
        )
        if source is not None:
            report["quantizer"] = source
        (out / f"{key}.json").write_text(json.dumps(report, indent=2))
        print(args.dataset, variant, key, scores, flush=True)

    ft = fresh()
    print("H", args.dataset, variant, flush=True)
    base = fit(ft, train[0], limits[0], args.epochs, args.lr, args.batch, args.seed)
    torch.save(ft.state_dict(), out / "M.pt")
    measure(ft, 1, "base", base)
    for p in [2, 3]:
        frozen = fresh()
        frozen.load_state_dict(
            torch.load(out / "M.pt", map_location=device, weights_only=True)
        )
        measure(frozen, p, "frozen", None)
        del frozen
        stats = fit(
            ft,
            train[p - 1],
            limits[p - 1],
            args.ft_epochs,
            args.ft_lr,
            args.batch,
            args.seed + p,
        )
        torch.save(ft.state_dict(), out / f"M{p - 1}.pt")
        measure(ft, p, "ft", stats)
        refit = fresh()
        stats = fit(
            refit,
            torch.cat(train[:p]),
            limits[p - 1],
            args.epochs,
            args.lr,
            args.batch,
            args.seed,
        )
        measure(refit, p, "retrain", stats)
        del refit


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["mind", "beauty"])
    ap.add_argument(
        "--models",
        nargs="+",
        default=["pq", "rq", "atomic"],
        choices=["pq", "rq", "atomic", "rqvae-coll", "rqvae-loss"],
    )
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--ft-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--ft-lr", type=float, default=0.0003)
    ap.add_argument("--out", default="runs")
    run(ap.parse_args())
