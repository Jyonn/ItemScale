"""Fit PQ or residual K-means on H only. Append new items without changing old rows."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from autoencoders import (
    ProductQuantizedAutoencoderModel,
    ResidualQuantizedAutoencoderModel,
)
from autoencoders.data.base import TensorSpec
from torch import nn

from prepare import DATA

K = 256
MOD = 1 << 32
MULT = 2654435761


def address(first, stop):
    if not 0 <= first <= stop <= MOD:
        raise ValueError("32-bit address space exceeded")
    # Odd multiplication and xor-shift both permute the 32-bit namespace.
    x = torch.arange(first, stop, dtype=torch.long) * MULT % MOD
    x = x ^ (x >> 16)
    return (x[:, None] >> torch.tensor([24, 16, 8, 0])).byte()


def invert(a):
    x = (a.long() << torch.tensor([24, 16, 8, 0])).sum(1)
    return ((x ^ (x >> 16)) * pow(MULT, -1, MOD)) % MOD


def quantizer(kind, width):
    cls, args = {
        "pq": (ProductQuantizedAutoencoderModel, {"num_codebooks": 4}),
        "rq": (ResidualQuantizedAutoencoderModel, {"num_quantizers": 4}),
    }[kind]
    cfg = cls.config_class(
        latent_dim=width, codebook_size=K, kmeans_init=True, kmeans_iters=15, **args
    )
    return cls(
        config=cfg,
        sample_spec=TensorSpec(shape=(width,)),
        encoder=nn.Identity(),
        decoder=nn.Identity(),
    ).eval()


@torch.no_grad()
def append(q, vectors, start):
    digits = q.quantize(vectors)[1].cpu()
    assert digits.shape == (len(vectors), 4) and 0 <= digits.min() and digits.max() < K
    return torch.cat([digits.byte(), address(start, start + len(digits))], 1)


@torch.inference_mode()
def embed(text, device):
    from transformers import AutoModel, AutoTokenizer

    root = DATA / "MiniLM"
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    net = AutoModel.from_pretrained(root, local_files_only=True).to(device).eval()
    chunks = []
    for i in range(0, len(text), 256):
        batch = tok(
            text[i : i + 256],
            truncation=True,
            max_length=96,
            padding=True,
            return_tensors="pt",
        ).to(device)
        out = net(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1)
        chunks.append(F.normalize((out * mask).sum(1), dim=1).cpu())
    return torch.cat(chunks)


def process(name, device):
    folder = Path("cache") / name
    periods = json.loads((folder / "meta.json").read_text())["periods"]
    text = [json.loads(line)[1] for line in (folder / "catalog.jsonl").open()]
    cache = folder / "minilm.pt"
    if not cache.exists():
        torch.save(embed(text, device), cache)
    x = torch.load(cache, weights_only=True).to(device)
    assert len(x) == len(text) == periods[-1]["items"]
    for kind in ("pq", "rq"):
        torch.manual_seed(2026)
        q = quantizer(kind, x.shape[1]).to(device)
        q.initialize_codebooks(x[: periods[0]["items"]])
        torch.save(q.cpu().state_dict(), folder / f"{kind}-quantizer.pt")
        q.to(device)
        tables, stats, start = [], [], 0
        for period in periods:
            stop = period["items"]
            tables.append(append(q, x[start:stop], start))
            codes = torch.cat(tables)
            assert torch.equal(invert(codes[:, 4:]), torch.arange(stop))
            _, counts = codes[:, :4].unique(dim=0, return_counts=True)
            stats.append(
                {
                    "n": stop,
                    "added": stop - start,
                    "bytes": codes.nbytes,
                    "semantic_shared": int(counts[counts > 1].sum()) / stop,
                    "effective": [len(row.unique()) for row in codes[:, :4].T],
                }
            )
            start = stop
        torch.save(codes, folder / f"{kind}.pt")
        (folder / f"{kind}.json").write_text(json.dumps(stats, indent=2))
        print(name, kind, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["mind", "beauty"])
    process(parser.parse_args().dataset, "cuda" if torch.cuda.is_available() else "cpu")
