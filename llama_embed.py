"""Freeze Meta-Llama-3-8B and cache its final nonpadding token for each catalog row."""

import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from prepare import DATA

WEIGHTS = DATA / "Meta-Llama-3-8B"
MODEL = "meta-llama/Meta-Llama-3-8B"
SHA = [
    "f2c144103072514542e327fa8080bd375cb300f2d453fba9ca3aea81d0d4cf33",
    "d9eee5f23d94405d90b7e9ff88b9443fee42f8528a658f54214c2aba7530d80c",
    "4b8fbc5e113f69768dd8de84661ea20af8a32b734a9976144b4236c447b40ccc",
    "5dc34e6bdf2da9e35f0d93b5c333c870f3677dc43dc3a91ea3a8ad28a1fe1acb",
]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def extract(ds, model, tok):
    folder = Path("cache") / ds
    src = folder / "catalog.jsonl"
    text = [json.loads(line)[1] for line in src.read_text().splitlines()]
    dest = folder / "llama3"
    dest.mkdir(exist_ok=True)
    cfg = {
        "model": MODEL,
        "width": 4096,
        "items": len(text),
        "catalog_sha": digest(src),
        "pooling": "last_nonpadding_token",
        "max_length": 96,
        "batch_size": 96,
        "weights_sha256": SHA,
        "tokenizer_sha256": digest(WEIGHTS / "tokenizer.json"),
    }
    marker = dest / "embedding.json"
    target = dest / "embedding.pt"
    if marker.exists() and target.exists() and json.loads(marker.read_text()) == cfg:
        return
    start = time.monotonic()
    out = torch.empty((len(text), 4096), dtype=torch.float32)
    for i in range(0, len(text), 96):
        batch = tok(
            text[i : i + 96],
            max_length=96,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        index = batch.attention_mask.sum(-1) - 1
        hidden = model(**batch, use_cache=False).last_hidden_state
        out[i : i + len(index)] = (
            hidden[torch.arange(len(index), device="cuda"), index].float().cpu()
        )
        if i % 4800 == 0:
            print(
                ds,
                i + len(index),
                len(text),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    assert torch.isfinite(out).all() and (out.norm(dim=1) > 0).all()
    torch.save(out, dest / "embedding.tmp")
    (dest / "embedding.tmp").replace(target)
    marker.write_text(json.dumps(cfg, indent=2))
    print(ds, "ready", out.shape, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    for i, sha in enumerate(SHA, 1):
        if digest(WEIGHTS / f"model-{i:05}-of-00004.safetensors") != sha:
            raise ValueError("Unexpected Llama 3 8B weights")
    print("Verified all four Meta-Llama-3-8B shards", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        WEIGHTS, local_files_only=True, padding_side="right"
    )
    tokenizer.pad_token = tokenizer.eos_token
    backbone = (
        AutoModel.from_pretrained(
            WEIGHTS,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            use_safetensors=True,
        )
        .to("cuda")
        .eval()
    )
    assert backbone.config.hidden_size == 4096
    for name in sys.argv[1:] or ["mind", "beauty"]:
        if name not in ("mind", "beauty"):
            raise ValueError(name)
        extract(name, backbone, tokenizer)
