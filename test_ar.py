import unittest

import torch
from torch.nn import functional as F

from ar_beam import Catalog, search
from ar_train import MODES, AutoregressiveTiger
from multitask import REC, collision_suffix


class BeamTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        rq = torch.randint(0, 4, (20, 4), dtype=torch.uint8)
        rq[1] = rq[0]
        rq[3] = rq[0]
        rq[19] = rq[0]
        self.codes = collision_suffix(rq)
        self.trie = Catalog(self.codes)

    def make(self, mode):
        return AutoregressiveTiger(self.codes, mode=mode, width=32, layers=2).eval()

    @staticmethod
    def oracle(model, hist, target):
        # Explicit unpadded history plus one code at a time; no KV cache.
        base = model.tokenize(hist)
        y = model.codes[target].long()
        pred = []
        for j in range(5):
            size = 0 if (j == 4 and model.mode == "dual") else j
            tokens = torch.cat([base, y[:, :size] + model.offset[:size]], 1)
            h = model.task_hidden(tokens, REC)[:, -1]
            w = model.t5.embed_tokens.weight[j * 256 : (j + 1) * 256]
            pred.append(F.linear(h * model.scale, w))
        return torch.stack(pred, dim=1)

    def test_teacher_prefix(self):
        x = torch.tensor([[1, 2, 3], [4, 5, -1]])
        y = torch.tensor([[2, 3, 6], [-1, 7, -1]])
        for mode in MODES:
            m = self.make(mode)
            actual = m.teacher_logits(x, y)
            expected = torch.cat(
                [
                    self.oracle(m, x[i : i + 1, : j + 1], y[i : i + 1, j])
                    for i, j in (y >= 0).nonzero().tolist()
                ]
            )
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
            loss = m.loss(x, y, 20)
            torch.testing.assert_close(
                loss,
                F.cross_entropy(
                    expected.flatten(0, 1), self.codes[y[y >= 0]].long().flatten()
                ),
            )
            loss.backward()
            self.assertEqual(m.aux_step, 0)
            self.assertTrue(
                (m.t5.embed_tokens.weight.grad.view(5, -1).norm(dim=1) > 0).all()
            )

    def test_independent_aid(self):
        x = torch.tensor([[1, 2], [1, 2]])
        y = torch.tensor([[-1, 3], [-1, 9]])
        for mode in MODES:
            m = self.make(mode)
            logits = m.teacher_logits(x, y)
            torch.testing.assert_close(logits[0, 0], logits[1, 0])
            self.assertEqual(torch.allclose(logits[0, 4], logits[1, 4]), mode == "dual")

    @torch.no_grad()
    def test_full_width_matches_exhaustive(self):
        x = torch.tensor([[2, 5, 0], [1, 9, 4]])
        visible = torch.tensor([13, 20])
        for mode in MODES:
            m = self.make(mode)
            top, values, sid, _paths = search(m, self.trie, x, visible, 20)
            for i, end in enumerate(visible.tolist()):
                y = torch.arange(end)
                logp = self.oracle(m, x[i : i + 1].expand(end, -1), y).log_softmax(-1)
                truth = logp.gather(2, m.codes[:end].long()[:, :, None]).squeeze(-1)
                sums = truth.sum(1)
                rank = sums.argsort(descending=True, stable=True)[:10]
                torch.testing.assert_close(values[i], sums[rank], atol=2e-5, rtol=1e-5)
                torch.testing.assert_close(top[i], rank)
                expected = (
                    truth[:, :4].sum(1).argsort(descending=True, stable=True)[:10]
                )
                torch.testing.assert_close(sid[i], expected)
                self.assertTrue((top[i] < end).all())

    def test_future_items_cannot_change_beams(self):
        x = torch.tensor([[2, 5]])
        for mode in MODES:
            model = self.make(mode)
            v = torch.tensor([10])
            a = search(model, self.trie, x, v, 10)
            b = search(model, Catalog(self.codes[:10]), x, v, 10)
            for left, right in zip(a[:3], b[:3], strict=True):
                torch.testing.assert_close(left, right)
