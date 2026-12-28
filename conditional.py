"""Compare global 2x1024 addresses with 4x256 and a local suffix. REC only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ar_beam import Catalog
from ar_beam import evaluate as beam_evaluate
from ar_train import SemanticTiger
from encode import MULT
from multitask import MultiTiger, collision_suffix
from rec_report import CONFIG
from run import best_rqvae, evaluate, fit, read_data

CAPACITY = 1024**2
ROOT = Path("runs/conditional")
MODES = ("cond42", "parallel42", "cond44", "cond41")
RECIPES = {
    "fixed": {},
    "cosine": {},
    "cosine-long": {"epochs": 10, "ft_epochs": 3, "lr": 5e-4, "ft_lr": 1e-4},
}


def address20(first, stop):
    if not 0 <= first <= stop <= CAPACITY:
        raise ValueError("20-bit address space exceeded")
    x = torch.arange(first, stop, dtype=torch.long) * MULT % CAPACITY
    x = x ^ (x >> 10)
    return torch.stack([x >> 10, x % 1024], dim=1).short()


def invert20(a):
    x = a[:, 0].long() * 1024 + a[:, 1].long()
    return ((x ^ (x >> 10)) * pow(MULT, -1, CAPACITY)) % CAPACITY


def catalog(raw, mode):
    if mode == "cond41":
        return collision_suffix(raw[:, :4])
    if mode == "cond44":
        return raw
    assert mode in ("cond42", "parallel42")
    a = address20(0, len(raw))
    assert torch.equal(invert20(a), torch.arange(len(raw)))
    return torch.cat([raw[:, :4].short(), a], 1)


class ConditionalTiger(SemanticTiger):
    mode = "conditional"

    def __init__(self, codes, trie, width=128, layers=4):
        super().__init__(
            codes,
            n_items=len(codes),
            objective="conditional",
            alpha=0,
            width=width,
            layers=layers,
        )
        # The last trie level is a list of item ids, not an AID vocabulary.
        self.register_buffer("groups", trie.routes[3], persistent=False)
        self.register_buffer("members", trie.next[4], persistent=False)
        ordinal = torch.empty_like(self.groups)
        g, j = torch.where(self.members >= 0)
        ordinal[self.members[g, j].long()] = j
        self.register_buffer("ordinal", ordinal, persistent=False)

    def group_logp(self, h, ids, valid):
        w = self.t5.embed_tokens.weight
        digits = self.codes[ids.clamp_min(0), 4:].long()
        scores = 0
        for i, rows in enumerate(w.split(self.radices)[4:]):
            logits = F.linear(h * self.scale, rows).float()
            scores = scores + logits.gather(-1, digits[..., i])
        scores = scores.masked_fill(~valid, -torch.inf)
        # An entirely empty beam must not cause NaNs, even before selection.
        scores = scores.masked_fill(~valid.any(-1, keepdim=True), 0)
        return scores.log_softmax(-1).masked_fill(~valid, -torch.inf)

    def loss(self, items, targets, limit):
        y = targets[targets >= 0]
        states = self.teacher_states(items, targets, 5)
        sid = torch.stack([self.sid_head(states[j], j) for j in range(4)], 1)
        sid_ce = F.cross_entropy(sid.flatten(0, 1), self.codes[y, :4].long().flatten())
        ids = self.members[self.groups[y]].long()
        logp = self.group_logp(states[4], ids, (ids >= 0) & (ids < limit))
        return (4 * sid_ce + F.nll_loss(logp, self.ordinal[y])) / 5


def folder(ds, mode, seed, recipe="fixed"):
    if recipe != "fixed":
        return Path("runs/schedule") / ds / recipe / str(seed) / mode
    return ROOT / ds / mode if seed == CONFIG["seed"] else ROOT / ds / str(seed) / mode


def experiment(ds, mode, train, test, limits, raw, source, seed, recipe="fixed"):
    dst = folder(ds, mode, seed, recipe)
    dst.mkdir(parents=True, exist_ok=True)
    codes = catalog(raw, mode)
    parallel = mode == "parallel42"
    cfg = dict(
        **CONFIG,
        layers=4,
        mode=mode,
        alignment_weight=0,
        beam=None if parallel else 50,
        code_sha256=hashlib.sha256(codes.numpy().tobytes()).hexdigest(),
    )
    cfg["seed"] = seed
    cfg.update(RECIPES[recipe])
    if recipe != "fixed":
        cfg.update(
            recipe=recipe,
            history_schedule={"warmup": 0.10, "floor": 1e-5},
            ft_schedule={"warmup": 0.05, "floor": 1e-6},
        )
    torch.manual_seed(seed)
    if parallel:
        model = MultiTiger(
            codes,
            n_items=len(codes),
            objective="item",
            alpha=0,
            width=cfg["width"],
            layers=cfg["layers"],
        )
    else:
        trie = Catalog(collision_suffix(raw[:, :4]).cuda())
        model = ConditionalTiger(codes, trie, width=cfg["width"], layers=cfg["layers"])
    model.cuda()
    cfg.update(
        rows=model.t5.embed_tokens.num_embeddings,
        parameters=sum(t.numel() for t in model.parameters()),
        code_bytes=codes.element_size() * codes.shape[1],
    )
    stages = []
    print(ds, cfg, flush=True)
    for p in (1, 2, 3):
        data = train[p - 1]
        x, y = data.chunk(2, dim=1)
        overlap = (y[:, :-1] >= 0) & (x[:, 1:] >= 0)
        assert torch.equal(y[:, :-1][overlap], x[:, 1:][overlap])
        assert int(data.max()) < limits[p - 1]
        stats = fit(
            model,
            data,
            limits[p - 1],
            cfg["epochs"] if p == 1 else cfg["ft_epochs"],
            cfg["lr"] if p == 1 else cfg["ft_lr"],
            cfg["batch"],
            cfg["seed"] if p == 1 else cfg["seed"] + p,
            schedule=cfg.get("history_schedule" if p == 1 else "ft_schedule"),
        )
        assert model.aux_step == 0
        torch.save(model.state_dict(), dst / f"p{p}.pt")
        path = dst / f"p{p}.npy"
        if parallel:
            evaluate(model, test[p], limits[p - 1], limits[p], cfg["batch"], path)
            ranks = np.load(path)
        else:
            result = beam_evaluate(model.eval(), trie, test[p], cfg["beam"], 64)
            np.save(path, result)
            ranks = result[:, 0]
        stats["hits"] = int((ranks <= 10).sum())
        stages.append(stats)
        print(ds, mode, p, stats, flush=True)
    (dst / "trained.json").write_text(
        json.dumps({"config": cfg, "source": source, "stages": stages}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["mind", "beauty"])
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--seeds", type=int, nargs="+", default=[CONFIG["seed"]])
    parser.add_argument("--recipe", choices=RECIPES, default="fixed")
    args = parser.parse_args()
    ds = args.dataset
    root = Path("cache") / ds
    train, test, limits = read_data(root, torch.device("cuda"))
    raw, source = best_rqvae(root, limits, "loss")
    for seed in args.seeds:
        for mode in args.modes:
            if not (folder(ds, mode, seed, args.recipe) / "trained.json").exists():
                experiment(
                    ds, mode, train, test, limits, raw, source, seed, args.recipe
                )
    print("COMPLETE")
