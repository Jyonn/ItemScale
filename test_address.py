import unittest

import numpy as np
import torch
from torch.nn import functional as F

from address_only import AddressOnly, N
from address_report import overlap
from encode import address
from multitask import MultiTiger


class Freeze(unittest.TestCase):
    def test_overlap_uses_only_arrivals_before_impression(self):
        all_ids = address(0, 600).numpy()
        visible = np.array([7, 8, 35, 120, 300, 600, 600])
        y = np.array([0, 1, 2, 3, 4, 5, 8])
        masks = np.array(
            [
                (all_ids[7:b] == all_ids[i]).any(0)
                for i, b in zip(y, visible, strict=True)
                if i < 7
            ]
        )
        got = overlap(y, visible, 7, len(all_ids))
        self.assertEqual(got["old_events"], 6)
        self.assertEqual(got["with_shared_row"], masks.any(1).sum())
        self.assertEqual(got["all_four_shared"], masks.all(1).sum())

    def test_active_rows_only_and_resumed_rec(self):
        torch.manual_seed(37)
        codes = torch.tensor([[1] * 8, [2] * 8, [3] * 4 + [1] * 4], dtype=torch.uint8)
        model = MultiTiger(codes, n_items=3, width=32, objective="item", alpha=0.2)
        model.eval()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        opt = AddressOnly(model, 1e-4)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        ids = codes[:, 4:].long() + model.offset[4:] - N
        torch.testing.assert_close(
            model.align_logits(codes[:, 4:]),
            model.align_embeddings(F.embedding(ids, opt.addr)),
        )
        opt.step([0, 2])
        prev = opt.addr.clone()
        opt.step([1])
        torch.testing.assert_close(prev[ids[0]], opt.addr[ids[0]], rtol=0, atol=0)
        stats = opt.finish(1)
        self.assertEqual(stats["touched"], 8)
        self.assertEqual(stats["changed"], 8)
        self.assertEqual(stats["old_sharing"], 1)
        self.assertFalse(model.training)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        for key, v in model.state_dict().items():
            if key == "t5.embed_tokens.weight":
                rows = (v != before[key]).any(1).nonzero().flatten()
                self.assertEqual(set(rows.tolist()), set((ids + N).flatten().tolist()))
            else:
                self.assertTrue(torch.equal(v, before[key]))
        model.alpha = 0
        model.loss(torch.tensor([[0, 1]]), torch.tensor([[1, 2]]), 3).backward()
        self.assertGreater(float(model.t5.embed_tokens.weight.grad[:N].abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
