"""Independently expand visible catalog prefixes without a KV cache on sample queries."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ar_beam import Catalog, search
from ar_train import MODES, ROOT, build
from four_report import export
from multitask import REC


def independent(model, hist, first, width):
    # Scalar reference, preserve insertion order of the beam, then ascending digit.
    base = model.tokenize(hist)
    beam = [((), 0.0)]
    w = model.t5.embed_tokens.weight
    aid = None
    for j in range(5):
        if j == 4 and model.mode == "dual":
            lp = aid.expand(len(beam), -1)
        else:
            suffix = torch.tensor(
                [prefix for prefix, _ in beam], device=hist.device, dtype=torch.long
            )
            tokens = torch.cat(
                [base.expand(len(beam), -1), suffix + model.offset[:j]], dim=1
            )
            h = model.task_hidden(tokens, REC)[:, -1]
            if j == 4 and model.mode == "conditional":
                # Rebuild the candidate list from visible item IDs. Normalize
                # each SID separately without calling the model's group head.
                logits = F.linear(h * model.scale, w).float()
                ranked = []
                for i, (prefix, prior) in enumerate(beam):
                    ids = first[prefix]
                    tokens = model.codes[ids, 4:].long() + model.offset[4:]
                    scores = logits[i, tokens].sum(1).log_softmax(0) + float(prior)
                    ranked.extend(zip(ids, scores.tolist(), strict=True))
                ranked.sort(key=lambda pair: (-pair[1], pair[0]))
                return [idx for idx, _ in ranked[:10]]
            if j == 0:
                aid = F.linear(h * model.scale, w[1024:]).float().log_softmax(-1)
            lp = (
                F.linear(h * model.scale, w[256 * j : 256 * (j + 1)])
                .float()
                .log_softmax(-1)
            )
        lp = lp.cpu().numpy()
        expanded = []
        for i, (prefix, prior) in enumerate(beam):
            for digit in sorted(first[prefix]):
                path = prefix + (digit,)
                score = float(np.float32(prior) + lp[i, digit])
                expanded.append((path, score))
        if j == 4:
            expanded.sort(key=lambda t: (-t[1], first[t[0]]))
            return [first[key] for key, _ in expanded[:10]]
        beam = sorted(expanded, key=lambda t: -t[1])[:width]


@torch.inference_mode()
def check(ds):
    root = Path("cache") / ds
    meta = json.loads((root / "meta.json").read_text())
    limits = [p["items"] for p in meta["periods"]]
    w = meta["window"]
    for mode in MODES:
        _, _, model = build(ds, limits, mode, torch.device("cuda"))
        model.eval()
        trie = Catalog(model.codes)
        codes = list(map(tuple, model.codes.tolist()))
        dst = ROOT / ds / mode
        for p in (1, 2, 3):
            data = np.loadtxt(root / f"{p}.tsv", dtype=np.int64)
            model.load_state_dict(
                torch.load(dst / f"p{p}.pt", map_location="cpu", weights_only=True)
            )
            for width in (20, 50):
                record = np.load(dst / f"p{p}-b{width}.npy")
                new = data[:, w] >= limits[p - 1]
                sample = set()
                for subset in [new, ~new, record[:, 0] <= 10]:
                    matches = np.flatnonzero(subset)
                    if len(matches):
                        sample.update(matches[[0, len(matches) // 2, -1]].tolist())
                different = 0
                rank_diff = 0
                for index in sorted(sample):
                    x = data[index]
                    history = torch.as_tensor(x[:w][x[:w] >= 0], device="cuda")[None, :]
                    avail = int(x[w + 1])
                    allowed = {}
                    for i in range(avail):
                        key = codes[i]
                        for j, c in enumerate(key):
                            allowed.setdefault(key[:j], set()).add(c)
                        allowed[key] = i
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        actual = search(
                            model,
                            trie,
                            history,
                            torch.tensor([avail], device="cuda"),
                            width,
                        )[0][0].tolist()
                        expected = independent(model, history, allowed, width)
                    different += int(actual != expected)
                    rank = expected.index(int(x[w])) + 1 if x[w] in expected else 11
                    rank_diff += int(record[index, 0] != rank)
                yield {
                    "dataset": ds,
                    "model": mode,
                    "period": p,
                    "width": width,
                    "queries": len(sample),
                    "list_mismatches": different,
                    "rank_mismatches": rank_diff,
                }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("results/ar"))
    args = ap.parse_args()
    rows = []
    for ds in ("beauty", "mind"):
        for row in check(ds):
            rows.append(row)
            print(row, flush=True)
    export(args.output / "audit.csv", rows)
