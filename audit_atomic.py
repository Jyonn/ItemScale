"""Check unseen Atomic rows and permute their ID assignments without training."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from four_report import export
from multitask import OUT, setup
from prepare import WINDOW as W
from rec_report import CONFIG


@torch.inference_mode()
def replay(model, rows, end):
    out = []
    for x in rows.split(CONFIG["batch"]):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model.ranks(x[:, :W], x[:, W], x[:, W + 1], end))
    return torch.cat(out).cpu().numpy()


@torch.inference_mode()
def audit(ds, trials):
    root = Path("cache") / ds
    path = OUT / ds / str(CONFIG["seed"]) / "atomic-rec"
    limits = [
        x["items"] for x in json.loads((root / "meta.json").read_text())["periods"]
    ]
    cfg, _, fresh = setup(ds, "atomic-rec", limits)
    model = fresh().eval()
    w = model.t5.embed_tokens.weight
    reference = w.detach().clone()
    records = []
    for p, k in enumerate(("p1-base", "p2-ft", "p3-ft"), 1):
        old, end = limits[p - 1 : p + 1]
        prev = np.loadtxt(root / f"{p - 1}.tsv", dtype=np.int64)
        assert prev[:, : W + 1].max() < old
        report = json.loads((path / f"{k}.json").read_text())
        assert report["config"]["seed"] == cfg.seed and report["config"]["layers"] == 4
        checkpoint = path / ("M.pt" if p == 1 else f"M{p - 1}.pt")
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        # AdamW also shrinks the rows with zero data gradient. Reproduce every decay.
        lr = cfg.lr if p == 1 else cfg.ft_lr
        decay = 1 - lr * 0.01
        for _ in range(report["train"]["steps"]):
            reference[old:].mul_(decay)
        err = float((reference[old:] - w[old:]).abs().max())
        print(ds, p, "max error after decay", err, flush=True)
        assert err < 1e-5
        untouched = w[old:end].clone()
        data = np.loadtxt(root / f"{p}.tsv", dtype=np.int64)
        mask = data[:, W] >= old
        observed = np.load(path / f"{k}.npy")[mask]
        selected = data[mask]
        target = selected[:, W]
        visible = selected[:, W + 1]
        assert np.all(target < visible) and np.all(visible <= end)
        repeat = (selected[:, :W] == target[:, None]).any(1)
        x = torch.as_tensor(selected, device="cuda")
        rng = torch.Generator().manual_seed(7413 + p)
        for trial in range(trials + 1):
            if trial:
                # Input/output embeddings are tied. Only switch the mapping of
                # current-period IDs, keeping the visible item mask intact.
                order = torch.randperm(end - old, generator=rng).cuda()
                w[old:end].copy_(untouched.index_select(0, order))
            rank = replay(model, x, end)
            if not trial:
                print(
                    ds,
                    p,
                    "raw rank mismatches",
                    int((rank != observed).sum()),
                    flush=True,
                )
                if not np.array_equal(rank, observed):
                    rank = replay(model, torch.as_tensor(data, device="cuda"), end)[
                        mask
                    ]
                np.testing.assert_array_equal(rank, observed)
            hit = rank <= 10
            records.append(
                {
                    "dataset": ds,
                    "period": p,
                    "trial": trial,
                    "new_items": end - old,
                    "new_events": len(x),
                    "repeat_events": int(repeat.sum()),
                    "hits": int(hit.sum()),
                    "repeat_hits": int((hit & repeat).sum()),
                    "distinct_hits": len(np.unique(target[hit])),
                    "original_hits_retained": int((hit & (observed <= 10)).sum()),
                    "ndcg10": float((hit / np.log2(rank + 1)).mean()),
                    "uniform_expected": float((10 / visible).sum()),
                    "max_decay_error": err,
                }
            )
            if trial in (0, 1, trials):
                print(records[-1], flush=True)
    return records


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["mind", "beauty"])
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--output", type=Path, default=Path("results/atomic"))
    args = ap.parse_args()
    rows = audit(args.dataset, args.trials)
    export(args.output / f"{args.dataset}.csv", rows)
    print("COMPLETE")
