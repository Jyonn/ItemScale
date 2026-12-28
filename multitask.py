"""Four-layer generative recommendation with separate REC and address-only ALIGN tasks."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from model import K, ParallelTiger
from rec_report import CONFIG
from run import best_rqvae, read_data, rolling

OUT = Path("runs/four")
REC, ALIGN = 0, 1
# objective, alignment weight, permute semantic rows
VARIANTS = {
    "rq4plus1": ("item", 0.0, False),
    "atomic-rec": ("atomic", 0.0, False),
    "token": ("token", 0.0, False),
    "item": ("item", 0.0, False),
    "mixed": ("mixed", 0.0, False),
    "shuffled": ("item", 0.0, True),
    "token-align": ("token", 0.2, False),
    "item-align": ("item", 0.2, False),
    "mixed-align": ("mixed", 0.2, False),
}


def collision_suffix(semantic):
    """Assign a per-RQ-tuple ordinal in append order, never by future group size."""
    if semantic.ndim != 2 or semantic.shape[1] != 4 or semantic.dtype != torch.uint8:
        raise ValueError("Expected four uint8 RQ codes per item")
    counts = {}
    digits = []
    for row in semantic.tolist():
        key = tuple(row)
        digit = counts.get(key, 0)
        if digit >= K:
            raise OverflowError(f"RQ tuple {key} exhausted all {K} suffixes")
        digits.append(digit)
        counts[key] = digit + 1
    return torch.cat([semantic, semantic.new_tensor(digits)[:, None]], dim=1)


def shuffle_semantics(codes, limits, seed):
    """Keep each period's multiset of semantic tuples, item order and addresses."""
    new = codes.clone()
    gen = torch.Generator().manual_seed(seed)
    for a, b in zip([0] + limits[:-1], limits, strict=True):
        new[a:b, :4] = codes[a:b, :4][torch.randperm(b - a, generator=gen)]
    return new


class MultiTiger(ParallelTiger):
    def __init__(self, codes, *, n_items, objective, alpha, width=128, layers=4):
        super().__init__(codes, n_items=n_items, width=width, layers=layers)
        assert self.atomic == (objective == "atomic") and (not self.atomic or not alpha)
        if alpha and self.stride != 8:
            raise ValueError("Address alignment requires four address codes")
        self.objective, self.alpha = objective, alpha
        # These two trainable start markers are never output candidates.
        self.task_ids = nn.Embedding(2, width)
        if alpha:
            self.align_head = nn.Linear(width, width, bias=False)
            nn.init.eye_(self.align_head.weight)
        self.aux_step = 0

    def task_hidden(self, tokens, task):
        return self.from_embeddings(self.t5.embed_tokens(tokens), task)

    def from_embeddings(self, x, task):
        prefix = self.task_ids.weight[task].view(1, 1, -1).expand(len(x), 1, -1)
        return self.t5(
            inputs_embeds=torch.cat([prefix, x], dim=1), use_cache=False
        ).last_hidden_state

    def forward(self, items):
        hidden = self.task_hidden(self.tokenize(items), REC)
        # Prefix occupies index 0. Read only the last position of each item.
        return hidden[:, self.stride :: self.stride]

    def align_logits(self, addresses):
        assert addresses.shape[1] == 4
        tokens = addresses.long() + self.offset[4:]
        return self.align_embeddings(self.t5.embed_tokens(tokens))

    def align_embeddings(self, embeddings):
        h = self.from_embeddings(embeddings, ALIGN)[:, -1]
        # Dedicated projection, tied to the semantic rows of the recommendation head.
        return F.linear(
            self.align_head(h) * self.scale, self.t5.embed_tokens.weight[: 4 * K]
        ).view(-1, 4, K)

    def rec_loss(self, logits, y, limit):
        if self.atomic:
            return F.cross_entropy(logits, y)
        if self.objective in ("token", "mixed"):
            tok = F.cross_entropy(logits.flatten(0, 1), self.codes[y].long().flatten())
            if self.objective == "token":
                return tok
        # Exact item normalization via code lookups. No item-specific weights.
        item = F.cross_entropy(self.scores(logits.float(), 0, limit), y)
        return item if self.objective == "item" else 0.5 * (item + tok)

    def loss(self, items, targets, limit):
        keep = targets >= 0
        y = targets[keep]
        logits = self.project(self(items)[keep], limit)
        main = self.rec_loss(logits, y, limit)
        if not self.alpha:
            return main
        # Isolate auxiliary dropout from the paired REC dropout and batch order.
        device = y.device
        with torch.random.fork_rng(devices=[device] if y.is_cuda else []):
            gen = (
                torch.cuda.default_generators[device.index]
                if y.is_cuda
                else torch.default_generator
            )
            gen.manual_seed(1000000 + self.aux_step)
            self.aux_step += 1
            labels = self.codes[y]
            pred = self.align_logits(labels[:, 4:])
            aux = F.cross_entropy(pred.flatten(0, 1), labels[:, :4].long().flatten())
        return main + self.alpha * aux


def setup(ds, variant, limits):
    objective, alpha, shuffled = VARIANTS[variant]
    opts = argparse.Namespace(
        **CONFIG,
        dataset=ds,
        layers=4,
        out=str(OUT),
        objective=objective,
        alignment_weight=alpha,
        shuffle=shuffled,
        task_ids={"REC": REC, "ALIGN": ALIGN},
    )
    codes = source = None
    if objective != "atomic":
        codes, source = best_rqvae(Path("cache") / ds, limits, "loss")
        if variant == "rq4plus1":
            codes = collision_suffix(codes[:, :4])
            source["sid_sha256"] = hashlib.sha256(codes.numpy().tobytes()).hexdigest()
            opts.suffix = "same-prefix-admission-ordinal"
        if shuffled:
            codes = shuffle_semantics(codes, limits, opts.seed)
            source["permuted_sha256"] = hashlib.sha256(
                codes.numpy().tobytes()
            ).hexdigest()

    def fresh():
        torch.manual_seed(opts.seed)
        return MultiTiger(
            codes,
            n_items=limits[-1],
            objective=objective,
            alpha=alpha,
            width=opts.width,
            layers=opts.layers,
        ).cuda()

    return opts, source, fresh


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("datasets", nargs="+", choices=["mind", "beauty"])
    args = parser.parse_args()
    device = torch.device("cuda")
    for ds in args.datasets:
        variant = args.variant
        folder = OUT / ds / str(CONFIG["seed"]) / variant
        if (folder / "p3-retrain.json").exists():
            assert len(list(folder.glob("p*.json"))) == 7
            json.loads((folder / "p3-retrain.json").read_text())
            print("Already complete", ds, variant)
            continue
        train, test, limits = read_data(Path("cache") / ds, device)
        opts, source, fresh = setup(ds, variant, limits)
        rolling(opts, variant, train, test, limits, device, fresh, source)
    print("COMPLETE", args.variant)
