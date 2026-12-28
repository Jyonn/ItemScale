"""Causal T5 SID model. A single step emits all code distributions in parallel."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import T5Config
from transformers.models.t5.modeling_t5 import T5Stack

K = 256


class ParallelTiger(nn.Module):
    def __init__(self, codes=None, *, n_items, width=128, layers=2):
        super().__init__()
        self.atomic = codes is None
        self.stride = 1 if self.atomic else codes.shape[1]
        self.radices = (
            (K,) * self.stride if self.stride != 6 else (K, K, K, K, 1024, 1024)
        )
        vocab = n_items if self.atomic else sum(self.radices)
        if codes is not None:
            assert self.stride in (5, 6, 8)
            assert codes.shape == (n_items, self.stride)
            if self.stride == 6:
                assert codes.dtype == torch.int16
                assert (codes >= 0).all() and (
                    codes < codes.new_tensor(self.radices)
                ).all()
            else:
                assert codes.dtype == torch.uint8
        self.register_buffer("codes", codes, persistent=False)
        offsets = torch.tensor([sum(self.radices[:j]) for j in range(self.stride)])
        self.register_buffer("offset", offsets, persistent=False)
        cfg = T5Config(
            vocab_size=vocab,
            d_model=width,
            d_ff=4 * width,
            d_kv=width // 4,
            num_heads=4,
            num_layers=layers,
            is_decoder=True,
            use_cache=False,
            is_encoder_decoder=False,
            dropout_rate=0.1,
        )
        self.t5 = T5Stack(cfg, nn.Embedding(vocab, width))
        # Decoder-only variant. T5Block skips cross attention with no encoder states.
        for block in self.t5.block:
            del block.layer[1]
        self.scale = width**-0.5

    def tokenize(self, items):
        # Right padding can never be attended to from a valid prefix.
        idx = items.clamp_min(0)
        return idx if self.atomic else (self.codes[idx].long() + self.offset).flatten(1)

    def forward(self, items):
        hidden = self.t5(
            input_ids=self.tokenize(items), use_cache=False
        ).last_hidden_state
        return hidden[:, self.stride - 1 :: self.stride]

    def project(self, h, limit=None):
        w = self.t5.embed_tokens.weight
        if self.atomic:
            return F.linear(h * self.scale, w[:limit])
        out = F.linear(h * self.scale, w)
        if self.stride == 6:
            semantic = out[..., : 4 * K].unflatten(-1, (4, K))
            address = out[..., 4 * K :].unflatten(-1, (2, 1024))
            return torch.cat(
                [F.pad(semantic, (0, 1024 - K), value=-torch.inf), address], dim=-2
            )
        return out.unflatten(-1, (self.stride, K))

    def loss(self, items, targets, limit):
        keep = targets >= 0
        h = self(items)[keep]
        scores = self.project(h, limit)
        y = targets[keep]
        if self.atomic:
            return F.cross_entropy(scores, y)
        return F.cross_entropy(scores.flatten(0, 1), self.codes[y].long().flatten())

    def scores(self, logits, start, stop):
        if self.atomic:
            return logits[:, start:stop]
        c = self.codes[start:stop].long()
        # Position-wise log-softmax normalizers are constant across candidates.
        total = logits[:, 0].index_select(1, c[:, 0])
        for j in range(1, self.stride):
            total.add_(logits[:, j].index_select(1, c[:, j]))
        return total

    @torch.no_grad()
    def ranks(self, items, target, available, end, block_size=8192):
        last = (items >= 0).sum(1) - 1
        h = self(items)[torch.arange(len(items), device=items.device), last]
        logits = self.project(h, end).float()
        if self.atomic:
            gold = logits.gather(1, target[:, None])
        else:
            v = logits.gather(2, self.codes[target].long().unsqueeze(-1)).squeeze(-1)
            gold = v[:, 0:1].clone()
            for j in range(1, self.stride):
                gold.add_(v[:, j : j + 1])
        rank = torch.ones_like(target)
        for a in range(0, end, block_size):
            b = min(a + block_size, end)
            s = self.scores(logits, a, b)
            ids = torch.arange(a, b, device=s.device)
            ahead = (s > gold) | ((s == gold) & (ids < target[:, None]))
            rank += (ahead & (ids < available[:, None])).sum(1)
        return rank
