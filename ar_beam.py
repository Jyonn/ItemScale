"""Causal prefix-constrained beam search. No target enters the search."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ar_train import MODES, ROOT, build
from model import K
from multitask import REC
from prepare import WINDOW as W


class Catalog:
    """Prefix edges store the earliest admitted item underneath each child."""

    def __init__(self, codes):
        n = len(codes)
        rows = codes.cpu().tolist()
        parents = [0] * n
        self.next = []
        self.earliest = []
        self.routes = []
        for j in range(5):
            nodes = {}
            children = []
            for p, row in zip(parents, rows, strict=True):
                children.append(nodes.setdefault((p, row[j]), len(nodes)))
            if j == 4:
                assert len(nodes) == n
            width = K if j < 4 else max(r[j] for r in rows) + 1
            edge = np.full((max(parents) + 1, width), -1, dtype=np.int32)
            first = np.full(len(nodes), n, dtype=np.int32)
            for i, (p, c, row) in enumerate(zip(parents, children, rows, strict=True)):
                edge[p, row[j]] = c
                first[c] = min(first[c], i)
            self.next.append(torch.from_numpy(edge).to(codes.device))
            self.earliest.append(torch.from_numpy(first).to(codes.device))
            self.routes.append(torch.tensor(children, device=codes.device))
            parents = children

    def allowed(self, level, nodes, available):
        child = self.next[level][nodes].long()
        ok = (child >= 0) & (self.earliest[level][child] < available[:, None, None])
        return child, ok


def shortlist(ids, scores, k):
    # Stable item ID tiebreak including the SID-only ablation.
    ids = ids.flatten(1)
    scores = scores.flatten(1)
    by_id = ids.argsort(dim=1, stable=True)
    order = scores.gather(1, by_id).argsort(dim=1, descending=True, stable=True)[:, :k]
    selected = by_id.gather(1, order)
    values = scores.gather(1, selected)
    return ids.gather(1, selected).masked_fill(~values.isfinite(), -1), values


@torch.inference_mode()
def search(model, trie, items, available, width, k=10):
    """Equal history lengths, no padding. Log-softmax before trie masking."""
    assert not model.training and 1 <= k <= width <= K
    n = len(items)
    device = items.device
    emb = model.t5.embed_tokens(model.tokenize(items))
    marker = model.task_ids.weight[REC].view(1, 1, -1).expand(n, 1, -1)
    output = model.t5(inputs_embeds=torch.cat([marker, emb], 1), use_cache=True)
    cache = output.past_key_values
    h = output.last_hidden_state[:, -1]
    aid = (
        model.aid_head(h).float().log_softmax(-1)[:, None, :]
        if model.mode == "dual"
        else None
    )
    nodes = torch.zeros((n, 1), device=device, dtype=torch.long)
    score = torch.zeros((n, 1), device=device)
    paths = []
    for j in range(4):
        logp = model.sid_head(h, j).float().log_softmax(-1).view(n, -1, K)
        child, ok = trie.allowed(j, nodes, available)
        joint = (score[:, :, None] + logp).masked_fill(~ok, -torch.inf).flatten(1)
        keep = joint.argsort(dim=1, descending=True, stable=True)[:, :width]
        score = joint.gather(1, keep)
        chosen = child.flatten(1).gather(1, keep)
        paths.append(chosen.masked_fill(~score.isfinite(), -1))
        if j < 3 or model.mode != "dual":
            prev = keep // K + torch.arange(n, device=device)[:, None] * nodes.shape[1]
            cache.reorder_cache(prev.flatten())
            token = (keep % K + j * K).reshape(-1, 1)
            output = model.t5(input_ids=token, use_cache=True, past_key_values=cache)
            cache = output.past_key_values
            h = output.last_hidden_state[:, -1]
        nodes = chosen.clamp_min(0)
    ids, ok = trie.allowed(4, nodes, available)
    sid = score[:, :, None].expand_as(ids).masked_fill(~ok, -torch.inf)
    if model.mode == "conditional":
        fused = sid + model.group_logp(h.view(n, width, -1), ids, ok)
    else:
        if aid is None:
            aid = model.aid_head(h).float().log_softmax(-1).view(n, width, K)
        fused = sid + aid[:, :, : ids.shape[-1]]
    top, values = shortlist(ids, fused, k)
    only, _ = shortlist(ids, sid, k)
    return top, values, only, paths


def rank10(ids, y):
    match = ids == y[:, None]
    return torch.where(match.any(1), match.long().argmax(1) + 1, 11)


@torch.inference_mode()
def evaluate(model, trie, data, width, batch):
    out = torch.empty((len(data), 6), dtype=torch.long, device=data.device)
    sizes = (data[:, :W] >= 0).sum(1)
    assert sizes.min() > 0
    errors = torch.zeros((), dtype=torch.long, device=data.device)
    for length in range(1, W + 1):
        indices = torch.where(sizes == length)[0]
        if not len(indices):
            continue
        for idx in indices.split(batch):
            d = data[idx]
            hist = d[:, :length]
            visible = d[:, W + 1]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=hist.is_cuda):
                top, _, only, paths = search(model, trie, hist, visible, width)
            for pred in (top, only):
                errors += ((pred < 0) | (pred >= visible[:, None])).sum()
                errors += (pred.sort(1).values.diff(dim=1) == 0).sum()
            y = d[:, W]
            reached = [
                (path == trie.routes[j][y, None]).any(1) for j, path in enumerate(paths)
            ]
            out[idx] = torch.stack([rank10(top, y), rank10(only, y), *reached], 1)
    assert errors.item() == 0 and (out[:, 2:].diff(dim=1) <= 0).all()
    assert not ((out[:, :2] <= 10) & (out[:, 5:] == 0)).any()
    return out.cpu().numpy().astype(np.uint8)


def decode(ds, mode, widths, batch):
    root = Path("cache") / ds
    dst = ROOT / ds / mode
    limits = [
        r["items"] for r in json.loads((root / "meta.json").read_text())["periods"]
    ]
    opts, source, model = build(ds, limits, mode, torch.device("cuda"))
    training = json.loads((dst / "trained.json").read_text())
    assert source == training["source"] and vars(opts) == training["config"]
    trie = Catalog(model.codes)
    model.eval()
    for p in (1, 2, 3):
        model.load_state_dict(
            torch.load(dst / f"p{p}.pt", map_location="cpu", weights_only=True)
        )
        data = torch.from_numpy(np.loadtxt(root / f"{p}.tsv", dtype=np.int64)).cuda()
        for width in widths:
            path = dst / f"p{p}-b{width}.npy"
            if path.exists():
                continue
            start = time.monotonic()
            out = evaluate(model, trie, data, width, batch)
            tmp = dst / f"p{p}-b{width}.tmp.npy"
            np.save(tmp, out)
            tmp.replace(path)
            print(
                ds,
                mode,
                p,
                width,
                len(out),
                "hits",
                int((out[:, 0] <= 10).sum()),
                "seconds",
                time.monotonic() - start,
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["mind", "beauty"])
    ap.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    ap.add_argument("--widths", type=int, nargs="+", default=[20, 50])
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    for mode in args.modes:
        decode(args.dataset, mode, args.widths, args.batch)
    print("COMPLETE")
