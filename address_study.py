"""Fixed checkpoint sensitivity to the four address logits, retaining all input tokens."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from model import ParallelTiger
from report import paired
from run import evaluate


class WeightedTiger(ParallelTiger):
    weight = 1.0

    def project(self, h, limit=None):
        out = super().project(h, limit).float()
        out[:, 4:] *= self.weight
        return out


def study(dataset, seed):
    root = Path("cache") / dataset
    path = Path("runs") / dataset / str(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.loads((root / "meta.json").read_text())
    counts = [r["items"] for r in meta["periods"]]
    records = []
    for p in range(1, 4):
        data = torch.from_numpy(np.loadtxt(root / f"{p}.tsv", dtype=np.int64)).to(
            device
        )
        key = "p1-base" if p == 1 else f"p{p}-ft"
        ckpt = "M.pt" if p == 1 else f"M{p - 1}.pt"
        for kind in ["pq", "rq"]:
            folder = path / kind
            codes = torch.load(root / f"{kind}.pt", weights_only=True)
            primary = json.loads((folder / f"{key}.json").read_text())
            cfg = primary["config"]
            model = WeightedTiger(codes, n_items=counts[-1], width=cfg["width"]).to(
                device
            )
            model.load_state_dict(
                torch.load(folder / ckpt, weights_only=True, map_location=device)
            )
            ref = np.load(folder / f"{key}.npy")
            users = data[:, -2].cpu().numpy()
            for weight in [1.0, 0.25, 0.0]:
                model.weight = weight
                file = folder / f"{key}-addr{weight}.npy"
                metrics = evaluate(
                    model, data, counts[p - 1], counts[p], cfg["batch"], file
                )
                r = np.load(file)
                if weight == 1.0:
                    assert np.array_equal(r, ref), (
                        "Baseline drift during frozen checkpoint evaluation"
                    )
                diff, lo, hi = paired(r, ref, users)
                row = dict(
                    dataset=dataset,
                    model=kind,
                    period=p,
                    address_weight=weight,
                    **{g: metrics[g]["ndcg10"] for g in ["all", "old", "new"]},
                    delta_pp=diff,
                    lower95=lo,
                    upper95=hi,
                )
                records.append(row)
                print(row, flush=True)
    dest = Path("results") / str(seed)
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / f"{dataset}-address.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["mind", "beauty"])
    parser.add_argument("--seed", default=2026, type=int)
    args = parser.parse_args()
    study(args.dataset, args.seed)
