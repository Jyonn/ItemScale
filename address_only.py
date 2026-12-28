"""Update only the four address dictionaries on incoming catalog metadata."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from arrival import BASE, INIT_LR, alignment, arrivals, experiment
from model import K
from rec_report import CONFIG
from run import read_data

ROOT = Path("runs/address")
# Compare to the existing History-aligned checkpoint. Also isolate an entirely
# embedding-only alignment path, starting at the original Item CE checkpoint.
ARMS = {"warm": 1e-4, "warm-low": 1e-5, "strict": 1e-4, "strict-history": 0.0}
MULTI = {"warm-e3": 1e-4, "strict-e3": 1e-4, "strict-history-e3": 0.0}
ARMS.update(MULTI)
N = 4 * K


class AddressOnly:
    def __init__(self, model, lr):
        self.model, self.lr = model, lr
        self.flags = [p.requires_grad for p in model.parameters()]
        self.mode = model.training
        model.zero_grad(set_to_none=True)
        model.requires_grad_(False)
        w = model.t5.embed_tokens.weight
        self.fixed = [(p, p.detach().clone()) for p in model.parameters() if p is not w]
        self.semantic = w[:N].clone()
        # Separate leaf sharing only the address rows. No optimizer sees the full table.
        self.addr = w[N:].detach().requires_grad_()
        self.before = self.addr.detach().clone()
        self.m = torch.zeros_like(self.addr)
        self.v = torch.zeros_like(self.addr)
        self.t = torch.zeros((N, 1), device=w.device, dtype=torch.long)
        self.errors = torch.zeros((), device=w.device, dtype=torch.long)
        self.steps = 0

    def step(self, indices):
        model = self.model
        model.train()
        codes = model.codes[indices]
        ids = codes[:, 4:].long() + model.offset[4:] - N
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=codes.is_cuda):
            pred = model.align_embeddings(F.embedding(ids, self.addr))
            loss = F.cross_entropy(pred.flatten(0, 1), codes[:, :4].long().flatten())
        (g,) = torch.autograd.grad(loss, self.addr)
        with torch.no_grad():
            g.mul_((1.0 / (g.norm() + 1e-6)).clamp_max_(1.0))
            # Adam with one clock per row. Skip both momentum and weight changes
            # for inactive rows, including rows touched in earlier batches.
            active = torch.zeros_like(self.t, dtype=torch.bool)
            active[:, 0].scatter_(0, ids.flatten(), True)
            prev = self.addr.clone()
            self.t.add_(active)
            t = self.t.clamp_min(1).float()
            self.m.copy_(torch.where(active, self.m.lerp(g, 0.1), self.m))
            self.v.copy_(torch.where(active, self.v.lerp(g.square(), 0.001), self.v))
            delta = (self.m / (1 - 0.9**t)) / ((self.v / (1 - 0.999**t)).sqrt() + 1e-8)
            self.addr.copy_(torch.where(active, prev - self.lr * delta, prev))
            self.errors += ((self.addr != prev) & ~active).sum()
            self.steps += 1
        return loss.detach()

    @torch.no_grad()
    def finish(self, old):
        model = self.model
        w = model.t5.embed_tokens.weight
        assert all(p.grad is None and not p.requires_grad for p in model.parameters())
        assert all(torch.equal(p, b) for p, b in self.fixed)
        assert torch.equal(w[:N], self.semantic) and self.errors.item() == 0
        diff = (self.addr - self.before).abs()
        changed = diff.any(1)
        assert not (changed & (self.t[:, 0] == 0)).any()
        old_ids = model.codes[:old, 4:].long() + model.offset[4:] - N
        log = {
            "steps": self.steps,
            "touched": int((self.t > 0).sum()),
            "changed": int(changed.sum()),
            "old_sharing": int(changed[old_ids].any(1).sum()),
            "old_items": old,
            "max_change": float(diff.max()),
            "inactive_errors": int(self.errors),
            "fixed_errors": 0,
            "semantic_errors": 0,
        }
        for p, flag in zip(model.parameters(), self.flags, strict=True):
            p.requires_grad_(flag)
        model.train(self.mode)
        return log


class Plan:
    root = ROOT
    updater = AddressOnly

    def __init__(self, arm):
        self.lr = ARMS[arm]
        self.warm = arm.startswith("warm")
        self.epochs = 3 if arm in MULTI else 1
        if arm in MULTI:
            assert self.epochs == CONFIG["epochs"]

    def admit(self, opt, a, b):
        # Only this timestamp's metadata may be revisited before its first request.
        assert a < b and self.lr > 0
        return [opt.step(slice(a, b)) for _ in range(self.epochs)]

    def initialize(self, ds, model, count, batch):
        if self.warm:
            # P1 checkpoint of History-only control precedes all REC fine-tuning.
            # Evaluation in P1 made no writes.
            path = BASE / ds / "history/p1.pt"
            model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            return {"source": "history"}
        torch.manual_seed(2026)
        opt = AddressOnly(model, INIT_LR)
        trace = []
        for _ in range(self.epochs):
            loss = torch.zeros((), device=model.codes.device)
            for ids in torch.randperm(count, device=model.codes.device).split(batch):
                loss += len(ids) * opt.step(ids)
            trace.append({"loss": float(loss / count), **alignment(model, 0, count)})
        return {"source": "address", "freeze": opt.finish(0), "trace": trace}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", choices=ARMS)
    args = ap.parse_args()
    for ds in ["beauty", "mind"]:
        stops = arrivals(ds)
        data = read_data(Path("cache") / ds, torch.device("cuda"))
        for arm in args.arms:
            if not (ROOT / ds / arm / "summary.json").exists():
                experiment(ds, arm, stops, *data, address=Plan(arm))
    print("COMPLETE")
