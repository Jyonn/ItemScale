import unittest

import numpy as np
import torch
from torch.nn import functional as F

from multitask import ALIGN, REC, MultiTiger, collision_suffix
from suffix_report import categories


class Suffix(unittest.TestCase):
    def test_peer_not_visible_until_admission(self):
        result = categories(
            ["a", "b", "a", "a"],
            np.array([0, 0, 1, 2]),
            np.array([0, 0, 1, 2, 3]),
            np.array([2, 3, 4, 4, 4]),
        )
        np.testing.assert_array_equal(result, [0, 1, 0, 2, 2])

    def test_append(self):
        c = torch.tensor(
            [[1] * 4, [2] * 4, [1] * 4, [1, 1, 1, 2], [2] * 4, [1] * 4],
            dtype=torch.uint8,
        )
        ids = collision_suffix(c)
        self.assertEqual(ids[:, 4].tolist(), [0, 0, 1, 0, 1, 2])
        for n in range(len(c) + 1):
            self.assertTrue(torch.equal(ids[:n], collision_suffix(c[:n])))
        self.assertTrue(torch.equal(ids[:, :4], c))
        self.assertEqual(len(ids.unique(dim=0)), len(c))

    def test_capacity(self):
        c = torch.zeros((257, 4), dtype=torch.uint8)
        self.assertEqual(int(collision_suffix(c[:256])[-1, -1]), 255)
        with self.assertRaises(OverflowError):
            collision_suffix(c)

    def test_five_tokens_item_ce_ranks(self):
        torch.manual_seed(6)
        codes = collision_suffix(
            torch.tensor(
                [[1] * 4, [2] * 4, [1] * 4, [3] * 4, [2] * 4], dtype=torch.uint8
            )
        )
        model = MultiTiger(codes, n_items=5, width=32, objective="item", alpha=0).eval()
        self.assertEqual(model.t5.embed_tokens.weight.shape, (1280, 32))
        x = torch.tensor([[1, 2], [3, -1]])
        y = torch.tensor([[2, 3], [1, -1]])
        h = model(x)
        raw = model.task_hidden(model.tokenize(x), REC)
        torch.testing.assert_close(h, raw[:, [5, 10]])
        logits = model.project(h[y >= 0])
        self.assertEqual(logits.shape, (3, 5, 256))
        scores = torch.stack(
            [sum(logits[:, j, int(v)] for j, v in enumerate(row)) for row in codes],
            dim=1,
        )
        loss = model.loss(x, y, 4)
        torch.testing.assert_close(loss, F.cross_entropy(scores[:, :4], y[y >= 0]))
        loss.backward()
        self.assertEqual(model.aux_step, 0)
        self.assertEqual(float(model.task_ids.weight.grad[ALIGN].norm()), 0)
        self.assertGreater(float(model.t5.embed_tokens.weight.grad[1024:].norm()), 0)
        gold = torch.tensor([3, 1])
        avail = torch.tensor([5, 4])
        actual = model.ranks(x, gold, avail, 5, block_size=2)
        for i, row in enumerate([1, 2]):
            expected = scores[row, : avail[i]].argsort(descending=True, stable=True)
            self.assertEqual(
                int(actual[i]), int((expected == gold[i]).nonzero()[0, 0]) + 1
            )
        with self.assertRaises(ValueError):
            MultiTiger(codes, n_items=5, objective="item", alpha=0.2)
