"""Compare stable full-sort ranks against sampled saved states and check alignment labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from arrival import BASE, RATES, alignment
from four_report import export
from mind_seeds import MODELS, SEEDS
from multitask import OUT, REC, setup
from rec_report import CONFIG


@torch.inference_mode()
def replay(ds, *, base=BASE, rates=RATES, include_seeds=True, baselines=()):
    root = Path("cache") / ds
    meta = json.loads((root / "meta.json").read_text())
    limits = [x["items"] for x in meta["periods"]]
    w = meta["window"]
    batch = CONFIG["batch"]
    trials = [(2026, k) for k in rates]
    trials.extend((2026, k) for k in baselines)
    if include_seeds and ds == "mind":
        trials.extend((seed, name) for seed in SEEDS for name in MODELS)
    for p in [1, 2, 3]:
        arr = np.loadtxt(root / f"{p}.tsv", dtype=np.int64)
        end = limits[p]
        for seed, name in trials:
            variant = "item-align" if name in rates else name
            _, source, fresh = setup(ds, variant, limits)
            model = fresh()
            if name in rates:
                folder = base / ds / name
                log = json.loads((folder / "summary.json").read_text())[p - 1]
                assert source == log["source"]
                state = folder / f"p{p}.pt"
                ranks = np.load(folder / f"p{p}.npy")
                # Only the final arrival block shares a fixed checkpoint.
                start = np.searchsorted(arr[:, w + 1], end)
                assert start < len(arr)
                ix = [slice(j, j + batch) for j in range(start, len(arr), batch)]
            else:
                if seed == 2026:
                    folder = OUT / ds / str(seed) / name
                    state = folder / ["M.pt", "M1.pt", "M2.pt"][p - 1]
                    ranks = np.load(
                        folder / ("p1-base.npy" if p == 1 else f"p{p}-ft.npy")
                    )
                else:
                    folder = BASE / ds / str(seed) / name
                    state = folder / f"p{p}.pt"
                    ranks = np.load(folder / f"p{p}.npy")
                last = (len(arr) - 1) // batch
                ix = [slice(t * batch, (t + 1) * batch) for t in [0, last // 2, last]]
            model.load_state_dict(
                torch.load(state, weights_only=True, map_location="cpu")
            )
            model.eval()
            if name in rates:
                assert alignment(model, limits[p - 1], end) == log["new_alignment"]
            count = 0
            for block in ix:
                x = torch.from_numpy(arr[block]).cuda()
                hist = x[:, :w]
                ids = hist.clamp_min(0)
                if not model.atomic:
                    ids = (
                        model.codes[ids].long() + torch.arange(8, device="cuda") * 256
                    ).flatten(1)
                pos = (hist >= 0).sum(1) * model.stride
                emb = model.t5.embed_tokens
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    marker = (
                        model.task_ids.weight[REC].view(1, 1, -1).expand(len(x), 1, -1)
                    )
                    h = model.t5(
                        inputs_embeds=torch.cat([marker, emb(ids)], 1), use_cache=False
                    ).last_hidden_state
                    logits = F.linear(
                        h[torch.arange(len(x), device="cuda"), pos] * model.scale,
                        emb.weight[:end] if model.atomic else emb.weight,
                    ).float()
                if model.atomic:
                    scores = logits
                else:
                    scores = torch.zeros(len(x), end, device="cuda")
                    for i in range(8):
                        scores += logits[:, i * 256 + model.codes[:end, i].long()]
                scores.masked_fill_(
                    torch.arange(end, device="cuda")[None, :] >= x[:, w + 1, None],
                    -torch.inf,
                )
                order = torch.argsort(scores, dim=1, descending=True, stable=True)
                rank = (order == x[:, w, None]).int().argmax(1) + 1
                np.testing.assert_array_equal(rank.cpu().numpy(), ranks[block])
                count += len(x)
            yield {
                "dataset": ds,
                "seed": seed,
                "period": p,
                "model": name,
                "checked": count,
                "mismatches": 0,
            }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("results/arrival"))
    args = ap.parse_args()
    rows = [r for ds in ["mind", "beauty"] for r in replay(ds)]
    export(args.output / "audit.csv", rows)
    print(
        "Verified",
        sum(r["checked"] for r in rows),
        "ranks in",
        len(rows),
        "checkpoints",
    )
