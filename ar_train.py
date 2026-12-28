"""REC only. Teacher-forced 4+1, either serial or split into SID and AID."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from model import K
from multitask import OUT, REC, MultiTiger, setup
from run import fit, read_data

ROOT = Path("runs/ar")
MODES = ("dual", "serial")


class SemanticTiger(MultiTiger):
    def sid_head(self, h, j):
        assert 0 <= j < 4
        return F.linear(
            h * self.scale, self.t5.embed_tokens.weight[j * K : (j + 1) * K]
        )

    def teacher_states(self, items, targets, depth):
        # Target i doubles as the next history item for packed sequences.
        keep = targets >= 0
        next_items = F.pad(items[:, 1:], (0, 1), value=-1)
        seq = torch.cat([items[:, :1], torch.where(keep, targets, next_items)], dim=1)
        step = self.stride
        tokens = self.tokenize(seq)[:, : items.shape[1] * step + depth - 1]
        h = self.task_hidden(tokens, REC)
        return [h[:, step + j :: step][keep] for j in range(depth)]


class AutoregressiveTiger(SemanticTiger):
    """Identical parameterization to parallel 4+1, with two tied output heads."""

    def __init__(self, codes, *, mode, width=128, layers=4):
        super().__init__(
            codes,
            n_items=len(codes),
            objective="token",
            alpha=0.0,
            width=width,
            layers=layers,
        )
        assert self.stride == 5 and mode in MODES
        self.mode = mode

    def aid_head(self, h):
        return F.linear(h * self.scale, self.t5.embed_tokens.weight[4 * K :])

    def teacher_logits(self, items, targets):
        # The last predicted AID is never consumed. Split mode stops one token earlier.
        depth = 4 if self.mode == "dual" else 5
        states = self.teacher_states(items, targets, depth)
        sid = [self.sid_head(states[j], j) for j in range(4)]
        aid = self.aid_head(states[0] if self.mode == "dual" else states[4])
        return torch.stack([*sid, aid], dim=1)

    def loss(self, items, targets, limit):
        logits = self.teacher_logits(items, targets)
        labels = self.codes[targets[targets >= 0]].long()
        return F.cross_entropy(logits.flatten(0, 1), labels.flatten())


def build(ds, limits, mode, device):
    opts, source, initial = setup(ds, "rq4plus1", limits)
    # Reuse the exact serialized catalog and the same RNG seed, including the REC tag.
    ref = initial()
    model = AutoregressiveTiger(
        ref.codes, mode=mode, width=opts.width, layers=opts.layers
    ).to(device)
    model.load_state_dict(ref.state_dict())
    opts.objective = "token"
    opts.mode = mode
    opts.out = str(ROOT)
    return opts, source, model


def experiment(ds, mode, train, limits, device):
    opts, source, model = build(ds, limits, mode, device)
    base = OUT / ds / str(opts.seed) / "rq4plus1"
    assert source == json.loads((base / "p1-base.json").read_text())["quantizer"]
    dst = ROOT / ds / mode
    dst.mkdir(parents=True, exist_ok=True)
    rec = []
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
            opts.epochs if p == 1 else opts.ft_epochs,
            opts.lr if p == 1 else opts.ft_lr,
            opts.batch,
            opts.seed if p == 1 else opts.seed + p,
        )
        assert model.aux_step == 0
        rec.append(stats)
        torch.save(model.state_dict(), dst / f"p{p}.pt")
        print(ds, mode, p, stats, flush=True)
    (dst / "trained.json").write_text(
        json.dumps({"config": vars(opts), "source": source, "stages": rec}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["mind", "beauty"])
    ap.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    args = ap.parse_args()
    device = torch.device("cuda")
    train, _, limits = read_data(Path("cache") / args.dataset, device)
    for name in args.modes:
        if not (ROOT / args.dataset / name / "trained.json").exists():
            experiment(args.dataset, name, train, limits, device)
    print("COMPLETE")
