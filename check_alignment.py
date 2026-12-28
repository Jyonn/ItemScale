"""Check address-only decoding on seen items, old unlabelled items and new arrivals."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from four_report import ROOT, export
from multitask import OUT, VARIANTS, setup
from rec_report import CONFIG


def accuracy(pred, gold):
    assert len(pred) == len(gold) and len(pred) > 0
    equal = pred == gold

    # Expected slot accuracy under uniform random re-pairing within this cohort.
    # Preserve actual predicted and true code frequencies, including popular codes.
    def distribution(x):
        return np.stack([np.bincount(col, minlength=256) for col in x.T]) / len(x)

    chance = (distribution(pred) * distribution(gold)).sum(1).mean()
    return {
        "items": len(pred),
        "slot_acc": float(equal.mean()),
        "exact": int(equal.all(1).sum()),
        "chance": float(chance),
        "above_chance_pp": float(100 * (equal.mean() - chance)),
        **{f"slot{i}": float(a) for i, a in enumerate(equal.mean(0), 1)},
    }


@torch.inference_mode()
def check(ds):
    root = Path("cache") / ds
    meta = json.loads((root / "meta.json").read_text())
    limits = [s["items"] for s in meta["periods"]]
    exposures = np.zeros(limits[-1], dtype=np.int64)
    for p, state in enumerate(["M.pt", "M1.pt", "M2.pt"], 1):
        old, end = limits[p - 1 : p + 1]
        y = np.loadtxt(root / f"{p - 1}.tsv", dtype=np.int64, usecols=[meta["window"]])
        assert max(y) < old
        exposures += np.bincount(y, minlength=len(exposures))
        freq = exposures[:end]
        new = np.arange(end) >= old
        assert np.all(freq[new] == 0)
        for name, (_, alpha, _) in VARIANTS.items():
            if not alpha:
                continue
            args, source, fresh = setup(ds, name, limits)
            folder = OUT / ds / str(CONFIG["seed"]) / name
            key = f"p{p}-" + ("base" if p == 1 else "ft")
            record = json.loads((folder / f"{key}.json").read_text())
            assert vars(args) == record["config"] and source == record["quantizer"]
            model = fresh()
            model.load_state_dict(
                torch.load(folder / state, weights_only=True, map_location="cpu")
            )
            model.eval()
            preds = []
            for x in model.codes[:end, 4:].split(1024):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    preds.append(model.align_logits(x).argmax(-1))
            pred = torch.cat(preds).cpu().numpy()
            gold = model.codes[:end, :4].cpu().numpy()
            for cohort, mask in [
                ("seen", freq > 0),
                ("old_unseen", (freq == 0) & ~new),
                ("new", new),
                ("1-4", (freq >= 1) & (freq <= 4)),
                ("5-19", (freq >= 5) & (freq < 20)),
                ("20+", freq >= 20),
            ]:
                if mask.any():
                    yield {
                        "dataset": ds,
                        "model": name,
                        "period": p,
                        "group": cohort,
                        **accuracy(pred[mask], gold[mask]),
                    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=ROOT)
    args = ap.parse_args()
    result = [r for ds in ["mind", "beauty"] for r in check(ds)]
    export(args.output / "alignment.csv", result)
    print("Verified alignment", len(result), "cohorts")
