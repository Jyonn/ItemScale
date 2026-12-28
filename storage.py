"""Exact address roundtrip and static storage accounting without allocating a V x d matrix."""

import json

import torch

from encode import address, invert


def capacity(count, width):
    atomic = 2 * count * width
    codes = count * 8
    embedding = 8 * 256 * width * 2
    return {
        "items": count,
        "width": width,
        "atomic_bytes": atomic,
        "sid_bytes": codes,
        "shared_table_bytes": embedding,
        "reduction": atomic / (codes + embedding),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    size = 201_000_000
    for first in range(0, size, 1_000_000):
        last = min(first + 1_000_000, size)
        assert torch.equal(invert(address(first, last)), torch.arange(first, last))
    result = {
        "addresses_verified": size,
        "errors": 0,
        "budgets": [
            capacity(n, w) for n in (12101, 51282, 200_000_000) for w in (128, 256)
        ],
    }
    print(json.dumps(result, indent=2))
