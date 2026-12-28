import unittest

import numpy as np
import torch

from dynamic import cumulative
from dynamic_report import cohorts, influence, item_gain, summarize
from dynamic_skip import checkpoint


class DynamicTests(unittest.TestCase):
    def test_cutoff(self):
        train = [
            torch.tensor([[0, 1], [1, 2]]),
            torch.tensor([[2, 3]]),
            torch.tensor([[3, 4]]),
        ]
        limits = [3, 4, 5, 6]
        for p in (2, 3):
            data, limit = cumulative(train, limits, p)
            self.assertEqual(limit, p + 2)
            self.assertEqual(data.tolist(), [[i, i + 1] for i in range(p + 1)])
        with self.assertRaises(ValueError):
            cumulative(train, limits, 1)
        train[1][0, -1] = 4
        with self.assertRaises(AssertionError):
            cumulative(train, limits, 2)

    def test_skip_uses_immediately_preceding_weights(self):
        for p, original, replica in [(2, "M.pt", "p1.pt"), (3, "M1.pt", "p2.pt")]:
            self.assertEqual(checkpoint("mind", 2026, "item", p).name, original)
            self.assertEqual(checkpoint("mind", 2029, "item", p).name, replica)

    def test_cohorts_by_first_admission(self):
        y = np.array([0, 2, 3, 4, 5, 6])
        groups = cohorts(y, [2, 3, 5, 7], 3, np.array([0, 3]))
        np.testing.assert_array_equal(y[groups["earlier"]], [0, 2])
        np.testing.assert_array_equal(y[groups["previous"]], [3, 4])
        np.testing.assert_array_equal(y[groups["current"]], [5, 6])
        np.testing.assert_array_equal(y[groups["previous-trained"]], [3])
        np.testing.assert_array_equal(y[groups["previous-no-target"]], [4])

    def test_dominant_target(self):
        ids = np.array([3, 3, 3, 5, 8])
        a = np.array([1, 1, 1, 11, 11])
        b = np.array([11, 11, 11, 1, 11])
        self.assertAlmostEqual(item_gain(ids, a), 1 / 3)
        result = influence(ids, [a], [b])
        self.assertEqual(result["influential_id"], 3)
        self.assertAlmostEqual(result["ndcg_delta"], 0.4)
        self.assertAlmostEqual(result["min_leave_one_out"], -0.5)
        self.assertAlmostEqual(result["max_leave_one_out"], 0.75)

    def test_match_by_seed(self):
        rows = []
        for strategy, pairs in [
            ("skip", [(1, 0.0), (2, 0.0)]),
            ("ft", [(1, 0.1), (2, 0.4)]),
            ("retrain", [(2, 0.3), (1, 0.2)]),
        ]:
            for seed, value in pairs:
                rows.append(
                    {
                        "dataset": "mind",
                        "period": 2,
                        "model": "item",
                        "group": "all",
                        "n": 120,
                        "strategy": strategy,
                        "seed": seed,
                        "ndcg10": value,
                        "recall10": 0.5,
                        "recall100": 0.6,
                        "hits": 60,
                        "distinct_hits": 10,
                        "most_hits_one_item": 12,
                        "item_ndcg10": value,
                    }
                )
        summary = list(summarize(rows))
        delta = next(r for r in summary if r.get("reference") == "retrain")
        self.assertAlmostEqual(delta["min_delta"], -0.1)
        self.assertAlmostEqual(delta["max_delta"], 0.1)
        self.assertEqual(delta["wins"], 1)
        self.assertEqual(
            next(r for r in summary if r.get("reference") == "skip")["relative_pct"], ""
        )
