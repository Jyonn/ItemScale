import unittest
from unittest.mock import patch

from period_train import folder
from reproduce import REFERENCE, differences, read_csv


class ReproductionTests(unittest.TestCase):
    def test_paired_report_uses_same_seed(self):
        rows = [
            {**r, "ndcg10": float(r["ndcg10"]), "n": int(r["n"])}
            for r in read_csv(REFERENCE / "metrics.csv")
        ]
        paired = list(differences(rows[::-1]))
        self.assertEqual(len(paired), 2 * 3 * 5 * 7)
        self.assertTrue(all(r["delta"] == 0 for r in paired))
        with self.assertRaises(AssertionError):
            list(differences([{**rows[0], "n": 0}]))

    def test_local_codes_never_resume_frozen_run(self):
        args = ("mind", 2026, "item", 2, "ft")
        with patch.dict("os.environ", ITEMSCALE_CODE_SOURCE="frozen"):
            frozen = folder(*args)
        with patch.dict("os.environ", ITEMSCALE_CODE_SOURCE="local"):
            local = folder(*args)
        self.assertNotEqual(frozen, local)
