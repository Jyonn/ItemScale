"""Replay a sample of real requests with an independent candidate scorer."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ar_beam import Catalog, search
from audit_beam import independent
from conditional import MODES, ROOT, ConditionalTiger, catalog
from four_report import export
from multitask import REC, MultiTiger, collision_suffix
from run import best_rqvae


@torch.inference_mode()
def replay(ds):
    root = Path("cache") / ds
    meta = json.loads((root / "meta.json").read_text())
    limits = [p["items"] for p in meta["periods"]]
    w = meta["window"]
    raw, _ = best_rqvae(root, limits, "loss")
    local = collision_suffix(raw[:, :4])
    trie = Catalog(local.cuda())
    keys = list(map(tuple, raw[:, :4].tolist()))
    for p in (1, 2, 3):
        data = np.loadtxt(root / f"{p}.tsv", dtype=np.int64)
        new = data[:, w] >= limits[p - 1]
        later = local[:, 4].numpy()[data[:, w]] > 0
        for mode in MODES:
            folder = ROOT / ds / mode
            codes = catalog(raw, mode)
            parallel = mode == "parallel42"
            if parallel:
                model = MultiTiger(codes, n_items=len(codes), objective="item", alpha=0)
            else:
                model = ConditionalTiger(codes, trie)
            model.load_state_dict(
                torch.load(folder / f"p{p}.pt", map_location="cpu", weights_only=True)
            )
            model.cuda().eval()
            record = np.load(folder / f"p{p}.npy")
            if not parallel:
                record = record[:, 0]
            sample = set()
            for mask in (new, ~new, later, record <= 10):
                indices = np.flatnonzero(mask)
                if len(indices):
                    sample.update(indices[[0, len(indices) // 2, -1]].tolist())
            different = rank_diff = 0
            set_diff = rechecks = fp32_diff = 0
            for idx in sorted(sample):
                row = data[idx]
                hist = torch.as_tensor(row[:w][row[:w] >= 0], device="cuda")[None, :]
                target, end = map(int, row[w : w + 2])
                if not parallel:
                    live = {}
                    for item, key in enumerate(keys[:end]):
                        for depth, c in enumerate(key):
                            live.setdefault(key[:depth], set()).add(c)
                        live.setdefault(key, []).append(item)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if parallel:
                        # Score every visible item via direct token weights.
                        h = model.task_hidden(model.tokenize(hist), REC)[0, -1]
                        scores = F.linear(
                            h * model.scale, model.t5.embed_tokens.weight
                        ).float()
                        tokens = model.codes[:end].long() + model.offset
                        expected = (
                            scores[tokens]
                            .sum(1)
                            .argsort(descending=True, stable=True)[:10]
                            .tolist()
                        )
                        logits = model.project(model(hist)[:, -1]).float()
                        actual = (
                            model.scores(logits, 0, end)[0]
                            .argsort(descending=True, stable=True)[:10]
                            .tolist()
                        )
                    else:
                        expected = independent(model, hist, live, 50)
                        actual = search(
                            model, trie, hist, torch.tensor([end], device="cuda"), 50
                        )[0][0].tolist()
                different += int(expected != actual)
                set_diff += int(set(expected) != set(actual))
                if expected != actual and not parallel:
                    rechecks += 1
                    reference = independent(model, hist, live, 50)
                    cached = search(
                        model, trie, hist, torch.tensor([end], device="cuda"), 50
                    )[0][0].tolist()
                    fp32_diff += int(reference != cached)
                rank = expected.index(target) + 1 if target in expected else 11
                rank_diff += int(rank != min(11, int(record[idx])))
            yield {
                "dataset": ds,
                "model": mode,
                "period": p,
                "queries": len(sample),
                "list_mismatches": different,
                "rank_mismatches": rank_diff,
                "set_mismatches": set_diff,
                "fp32_rechecks": rechecks,
                "fp32_list_mismatches": fp32_diff,
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/conditional"))
    args = parser.parse_args()
    rows = []
    for ds in ("beauty", "mind"):
        for row in replay(ds):
            print(row, flush=True)
            rows.append(row)
    export(args.output / "audit.csv", rows)
