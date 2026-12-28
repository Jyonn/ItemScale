import unittest

import torch
from torch.nn import functional as F

from ar_beam import Catalog, search
from conditional import CAPACITY, ConditionalTiger, address20, catalog, invert20
from encode import address
from multitask import REC, MultiTiger, collision_suffix


class GroupTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        rq = torch.randint(0, 7, (18, 4), dtype=torch.uint8)
        rq[[1, 7, 17]] = rq[0].clone()
        self.raw = torch.cat([rq, address(0, len(rq))], 1)
        self.trie = Catalog(collision_suffix(rq))

    def models(self):
        for mode in ("cond41", "cond42", "cond44"):
            yield ConditionalTiger(
                catalog(self.raw, mode), self.trie, width=16, layers=1
            ).eval()

    def test_address(self):
        a = address20(0, CAPACITY)
        self.assertTrue(((a >= 0) & (a < 1024)).all())
        self.assertTrue(torch.equal(invert20(a), torch.arange(CAPACITY)))
        self.assertTrue(torch.equal(a[35:75], address20(35, 75)))
        with self.assertRaises(ValueError):
            address20(CAPACITY, CAPACITY + 1)

    def test_mask_and_singleton(self):
        for m in self.models():
            h = torch.randn(3, 16, requires_grad=True)
            ids = torch.tensor([[0, 1, 7, 17]]).expand(3, -1)
            mask = ids < torch.tensor([[1], [7], [0]])
            out = m.group_logp(h, ids, mask)
            torch.testing.assert_close(out.exp().sum(1), torch.tensor([1.0, 1.0, 0.0]))
            self.assertTrue(out[~mask].isneginf().all())
            (-out[0, 0] - out[1, 1]).backward()
            self.assertEqual(h.grad[0].norm().item(), 0.0)
            self.assertGreater(h.grad[1].norm().item(), 0.0)

    @staticmethod
    def exhaustive(m, hist, end):
        # Recompute every item's causal representation without KV reuse.
        labels = m.codes[:end].long()
        token = labels + m.offset
        prefix = m.tokenize(hist).expand(end, -1)
        h = m.task_hidden(torch.cat([prefix, token[:, :4]], 1), REC)[:, -5:]
        w = m.t5.embed_tokens.weight
        sid = 0
        for j in range(4):
            v = F.linear(h[:, j] * m.scale, w[j * 256 : (j + 1) * 256])
            sid = sid + v.log_softmax(1).gather(1, labels[:, j : j + 1]).squeeze(1)
        score = (w[token[:, 4:]].sum(1) * h[:, 4] * m.scale).sum(1)
        same = (labels[:, None, :4] == labels[None, :, :4]).all(2)
        return (
            sid
            + score
            - score.expand(end, end).masked_fill(~same, -torch.inf).logsumexp(1)
        )

    @torch.no_grad()
    def test_teacher_and_beam(self):
        x = torch.tensor([[2, 0, 4], [6, 2, -1]])
        y = torch.tensor([[0, 4, 1], [-1, 7, -1]])
        for m in self.models():
            oracle = torch.stack(
                [
                    self.exhaustive(m, x[i : i + 1, : j + 1], 14)[y[i, j]]
                    for i, j in (y >= 0).nonzero().tolist()
                ]
            )
            torch.testing.assert_close(m.loss(x, y, 14), -oracle.mean() / 5)
            top, scores, _, _ = search(
                m, self.trie, x[:, :2], torch.tensor([14, 18]), 18
            )
            for i, end in enumerate((14, 18)):
                out = self.exhaustive(m, x[i : i + 1, :2], end)
                order = out.argsort(descending=True, stable=True)[:10]
                torch.testing.assert_close(top[i], order)
                torch.testing.assert_close(scores[i], out[order], atol=2e-5, rtol=1e-5)

    def test_parallel42(self):
        codes = catalog(self.raw, "parallel42")
        m = MultiTiger(
            codes, n_items=18, objective="item", alpha=0, width=16, layers=1
        ).eval()
        x = torch.tensor([[2], [5]])
        y = torch.tensor([[1], [7]])
        w = m.t5.embed_tokens.weight
        tokens = codes.long() + torch.tensor([0, 256, 512, 768, 1024, 2048])
        scores = F.linear(m(x)[:, 0] * m.scale, w[tokens].sum(1))
        loss = m.loss(x, y, 14)
        torch.testing.assert_close(loss, F.cross_entropy(scores[:, :14], y.flatten()))
        loss.backward()
        self.assertTrue(w.grad.isfinite().all())
        rank = 1 + (scores[:, :14] > scores.gather(1, y)).sum(1)
        torch.testing.assert_close(
            m.ranks(x, y.flatten(), torch.tensor([14, 14]), 18), rank
        )
