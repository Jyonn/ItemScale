"""Reconstruct inputs, logits and full ranks for first/middle/final batches of rolling checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from four_report import ARMS, ROOT, export
from model import K, ParallelTiger
from multitask import OUT, REC, VARIANTS, setup
from rec_report import CONFIG
from run import best_rqvae


@torch.inference_mode()
def replay(ds, names=ARMS, *, seed=CONFIG["seed"]):
    root = Path("cache") / ds
    meta = json.loads((root / "meta.json").read_text())
    w = meta["window"]
    limits = [s["items"] for s in meta["periods"]]
    batch = CONFIG["batch"]
    replica = seed != CONFIG["seed"]
    if replica:
        from arrival import BASE

        base = BASE / ds / str(seed)
    else:
        base = OUT / ds / str(seed)
    for p, ckpt in enumerate(["M.pt", "M1.pt", "M2.pt"], 1):
        rows = np.loadtxt(root / f"{p}.tsv", dtype=np.int64, ndmin=2)
        end = limits[p]
        stem = f"p{p}-" + ("base" if p == 1 else "ft")
        if replica:
            stem = f"p{p}"
            ckpt = stem + ".pt"
        last = (len(rows) - 1) // batch
        sample = [
            slice(j * batch, (j + 1) * batch) for j in sorted({0, last // 2, last})
        ]
        for name in names:
            folder = base / name
            if name in VARIANTS:
                config, source, fresh = setup(ds, name, limits)
                config.seed = seed
                if replica:
                    config.out = str(BASE)
                record = json.loads(
                    (folder / ("done.json" if replica else f"{stem}.json")).read_text()
                )
                assert record.get("quantizer") == source and record["config"] == vars(
                    config
                )
                model = fresh()
            else:
                codes = (
                    None if name == "atomic" else best_rqvae(root, limits, "loss")[0]
                )
                model = ParallelTiger(
                    codes, n_items=limits[-1], width=CONFIG["width"], layers=4
                ).cuda()
            model.load_state_dict(
                torch.load(folder / ckpt, weights_only=True, map_location="cpu")
            )
            model.eval()
            ranks = np.load(folder / f"{stem}.npy")
            tested = 0
            for chunk in sample:
                data = torch.from_numpy(rows[chunk]).cuda()
                hist = data[:, :w]
                count = (hist >= 0).sum(1)
                ids = hist.clamp_min(0)
                if not model.atomic:
                    ids = (
                        model.codes[ids].long()
                        + torch.arange(model.stride, device="cuda") * K
                    ).flatten(1)
                emb = model.t5.embed_tokens
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = emb(ids)
                    pos = count * model.stride - 1
                    if name in VARIANTS:
                        marker = (
                            model.task_ids.weight[REC]
                            .view(1, 1, -1)
                            .expand(len(ids), 1, -1)
                        )
                        x = torch.cat([marker, x], 1)
                        pos += 1
                    hidden = model.t5(
                        inputs_embeds=x, use_cache=False
                    ).last_hidden_state
                    h = hidden[torch.arange(len(data), device="cuda"), pos]
                    logits = F.linear(
                        h * model.scale,
                        emb.weight[:end] if model.atomic else emb.weight,
                    ).float()
                if model.atomic:
                    scores = logits
                else:
                    scores = torch.zeros((len(data), end), device="cuda")
                    for j in range(model.stride):
                        scores += logits[:, j * K + model.codes[:end, j].long()]
                scores.masked_fill_(
                    torch.arange(end, device="cuda")[None, :] >= data[:, w + 1, None],
                    -torch.inf,
                )
                order = torch.argsort(scores, dim=1, descending=True, stable=True)
                rank = (order == data[:, w, None]).int().argmax(1) + 1
                np.testing.assert_array_equal(rank.cpu().numpy(), ranks[chunk])
                tested += len(data)
            yield {
                "dataset": ds,
                "period": p,
                "model": name,
                "tested": tested,
                "mismatches": 0,
            }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=ROOT)
    args = ap.parse_args()
    checks = [r for ds in ["mind", "beauty"] for r in replay(ds)]
    export(args.output / "replay.csv", checks)
    print(
        "Matched",
        sum(r["tested"] for r in checks),
        "samples across",
        len(checks),
        "checkpoints",
    )
