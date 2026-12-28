"""Independently rank the whole visible catalog for each base/FT event, including new items."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from model import ParallelTiger
from rec_report import CONFIG, MODELS, RUN, SID
from run import best_rqvae


@torch.inference_mode()
def replay(ds):
    root = Path("cache") / ds
    meta = json.loads((root / "meta.json").read_text())
    w = meta["window"]
    limits = [s["items"] for s in meta["periods"]]
    codes, src = best_rqvae(root, limits, "coll")
    for p, state in enumerate(["M.pt", "M1.pt", "M2.pt"], 1):
        old, end = limits[p - 1 : p + 1]
        rows = torch.from_numpy(np.loadtxt(root / f"{p}.tsv", dtype=np.int64)).cuda()
        stem = f"p{p}-" + ("base" if p == 1 else "ft")
        for variant in MODELS:
            folder = RUN / ds / str(CONFIG["seed"]) / variant
            if variant == SID:
                assert (
                    src
                    == json.loads((folder / f"{stem}.json").read_text())["quantizer"]
                )
            model = ParallelTiger(
                codes if variant == SID else None,
                n_items=limits[-1],
                width=CONFIG["width"],
            )
            model.load_state_dict(
                torch.load(folder / state, weights_only=True, map_location="cpu")
            )
            model.cuda().eval()
            index = torch.arange(end, device="cuda")
            ranks, top = [], []
            for batch in rows.split(CONFIG["batch"]):
                history = batch[:, :w]
                last = (history >= 0).sum(1) - 1
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = model(history)[torch.arange(len(batch), device="cuda"), last]
                    logits = model.project(h, end).float()
                if model.atomic:
                    scores = logits
                else:
                    scores = torch.zeros((len(batch), end), device="cuda")
                    for i in range(8):
                        scores += logits[:, i, model.codes[:end, i].long()]
                scores.masked_fill_(index[None, :] >= batch[:, w + 1, None], -torch.inf)
                assert torch.isfinite(scores.gather(1, batch[:, w, None])).all()
                order = torch.argsort(scores, dim=1, descending=True, stable=True)
                rank = (order == batch[:, w, None]).int().argmax(1) + 1
                ranks.append(rank)
                top.append((order[:, :10] >= old).sum(1))
            rank = torch.cat(ranks).cpu().numpy()
            np.testing.assert_array_equal(rank, np.load(folder / f"{stem}.npy"))
            new = (rows[:, w] >= old).cpu().numpy()
            slots = torch.cat(top).cpu().numpy()
            result = {
                "dataset": ds,
                "period": p,
                "model": variant,
                "targets": len(rank),
                "new_targets": int(new.sum()),
                "new_hits": int((rank[new] <= 10).sum()),
                "new_hits100": int((rank[new] <= 100).sum()),
                "top10_slots": len(rank) * 10,
                "new_slots": int(slots.sum()),
                "queries_with_new": int((slots > 0).sum()),
                "best_new_rank": int(rank[new].min()),
            }
            print(result, flush=True)
            yield result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("results/llama3-rec"))
    dst = ap.parse_args().output
    dst.mkdir(exist_ok=True, parents=True)
    entries = [r for ds in ["mind", "beauty"] for r in replay(ds)]
    with (dst / "replay.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
    print("Matched", sum(r["targets"] for r in entries), "ranks")
