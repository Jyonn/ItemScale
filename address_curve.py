"""History-only fit diagnostic. Never read recommendation labels or select checkpoints."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from address_only import ROOT, AddressOnly
from arrival import INIT_LR
from four_report import export
from multitask import OUT, setup
from rec_report import CONFIG


@torch.no_grad()
def measure(model, count):
    model.eval()
    total = torch.zeros((), device=model.codes.device)
    correct = torch.zeros(4, device=total.device, dtype=torch.long)
    exact = 0
    for codes in model.codes[:count].split(1024):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=codes.is_cuda):
            logits = model.align_logits(codes[:, 4:])
        targets = codes[:, :4].long()
        total += F.cross_entropy(
            logits.float().flatten(0, 1), targets.flatten(), reduction="sum"
        )
        hit = logits.argmax(-1) == targets
        correct += hit.sum(0)
        exact += hit.all(1).sum()
    return {
        "eval_ce": float(total / (4 * count)),
        "slot_acc": float(correct.sum() / (4 * count)),
        "exact": int(exact),
        **{f"s{k + 1}": int(v) / count for k, v in enumerate(correct.tolist())},
    }


def fit_curve(ds):
    meta = json.loads((Path("cache") / ds / "meta.json").read_text())
    limits = [p["items"] for p in meta["periods"]]
    count = limits[0]
    opts, source, fresh = setup(ds, "item-align", limits)
    model = fresh()
    base = OUT / ds / str(CONFIG["seed"]) / "item"
    assert source == json.loads((base / "p1-base.json").read_text())["quantizer"]
    missing, extra = model.load_state_dict(
        torch.load(base / "M.pt", map_location="cpu", weights_only=True), strict=False
    )
    assert missing == ["align_head.weight"] and not extra
    model.alpha = 0.0
    torch.manual_seed(CONFIG["seed"])
    opt = AddressOnly(model, INIT_LR)
    rows = []
    for epoch in range(31):
        if epoch:
            for ids in torch.randperm(count, device=model.codes.device).split(
                opts.batch
            ):
                opt.step(ids)
        row = {
            "dataset": ds,
            "epoch": epoch,
            "items": count,
            "steps": opt.steps,
            "lr": INIT_LR,
            **measure(model, count),
        }
        rows.append(row)
        if epoch in (0, 1, 3, 10, 30):
            print(row, flush=True)
    log = opt.finish(0)
    assert log["steps"] == 30 * ((count + opts.batch - 1) // opts.batch)
    assert log["touched"] == 1024
    check = json.loads((ROOT / ds / "strict-e3" / "summary.json").read_text())[0][
        "initial"
    ]["trace"]
    for i, t in enumerate(check, 1):
        assert t["acc"] == rows[i]["slot_acc"] and t["exact"] == rows[i]["exact"]
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("results/address"))
    args = ap.parse_args()
    export(args.output / "history_curve.csv", fit_curve("beauty") + fit_curve("mind"))
    print("COMPLETE")
