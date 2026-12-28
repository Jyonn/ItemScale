import unittest

import numpy as np
import torch

from arrival import adapt, rank_block, schedule
from encode import address
from multitask import MultiTiger


class Admission(unittest.TestCase):
    def test_clock(self):
        plan = list(schedule(4, 10, [6, 7, 10], np.array([4, 4, 6, 10, 10])))
        self.assertEqual(
            plan, [(4, 4, 0, 2), (4, 6, 2, 3), (6, 7, 3, 3), (7, 10, 3, 5)]
        )
        self.assertEqual(
            [item for a, b, _, _ in plan for item in range(a, b)], list(range(4, 10))
        )
        for availability in [[6, 4], [5], [6, 11]]:
            with self.assertRaises(AssertionError):
                list(schedule(4, 10, [6, 7, 10], np.array(availability)))

    def test_no_feedback_or_future_codes(self):
        from copy import deepcopy

        torch.manual_seed(2026)
        table = torch.cat(
            [torch.randint(0, 256, (15, 4), dtype=torch.uint8), address(0, 15)], 1
        )
        a = MultiTiger(table, n_items=15, width=32, objective="item", alpha=0.2)
        b = deepcopy(a)
        b.codes[9:] = 0
        for model in (a, b):
            torch.manual_seed(123)
            opt = torch.optim.AdamW(model.parameters(), lr=0.0001)
            adapt(model, opt, slice(6, 9))
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(x, y)
        data = torch.full((3, 24), -1, dtype=torch.long)
        data[:, 0] = torch.tensor([1, 2, 3])
        data[:, 20] = torch.tensor([6, 7, 8])
        data[:, 21] = 9
        torch.testing.assert_close(rank_block(a, data, 9), rank_block(b, data, 9))
        self.assertFalse(a.training)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
