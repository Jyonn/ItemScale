import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from encode import MOD, address, append, invert, quantizer
from model import ParallelTiger
from prepare import WINDOW as W
from prepare import build
from run import read_data, run_variant, training_rows


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.codes = torch.cat(
            [torch.randint(0, 256, (19, 4), dtype=torch.uint8), address(0, 19)], 1
        )
        self.net = ParallelTiger(self.codes, n_items=19, width=32).eval()
        self.x = torch.tensor([[0, 2, 3], [1, 3, -1]])

    def test_address(self):
        for a, b in [(0, 100000), (200000000, 201000000), (MOD - 2, MOD)]:
            self.assertTrue(torch.equal(invert(address(a, b)), torch.arange(a, b)))
        with self.assertRaises(ValueError):
            address(MOD, MOD + 1)

    def test_append(self):
        x = torch.randn(300, 16)
        for kind in ["rq", "pq"]:
            q = quantizer(kind, 16)
            q.initialize_codebooks(x[:280])
            old = append(q, x[:280], 0)
            new = append(q, x[280:], 280)
            self.assertTrue(torch.equal(torch.cat([old, new]), append(q, x, 0)))
            self.assertTrue(torch.equal(invert(new[:, 4:]), torch.arange(280, 300)))

    def test_causal(self):
        m = self.net
        self.assertEqual(m.tokenize(self.x).shape, (2, 24))
        y = m(self.x)
        z = m(self.x[:, :2])
        torch.testing.assert_close(y[:, :2], z, atol=1e-5, rtol=1e-5)
        self.assertEqual(m.project(z).shape, (2, 2, 8, 256))
        hidden = m.t5(input_ids=m.tokenize(self.x)).last_hidden_state
        torch.testing.assert_close(y, hidden[:, [7, 15, 23]])
        loss = m.loss(self.x, torch.tensor([[2, 3, 8], [3, 10, -1]]), 19)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(m.t5.embed_tokens.weight.shape, (2048, 32))

    def test_rank(self):
        for m in (self.net, ParallelTiger(None, n_items=19, width=32).eval()):
            logits = m.project(m(self.x)[[0, 1], [2, 1]], 19)
            s = m.scores(logits, 0, 19)
            if not m.atomic:
                expected = torch.stack(
                    [
                        sum(logits[:, j, int(c)] for j, c in enumerate(code))
                        for code in self.codes
                    ],
                    1,
                )
                torch.testing.assert_close(s, expected)
            for target in [0, 3, 6]:
                r = m.ranks(
                    self.x, torch.tensor([target] * 2), torch.tensor([7, 19]), 19, 5
                )
                for j, n in enumerate([7, 19]):
                    ranked = sorted(range(n), key=lambda k: -float(s[j, k].detach()))
                    self.assertEqual(r[j], ranked.index(target) + 1)

    def test_rolling_refit(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            root = Path(d) / "mind"
            days = [datetime(2020, 1, i) for i in range(1, 4)]
            events = [(day, "u", [k], [k]) for day, k in zip(days, "cde")]
            build(
                dict.fromkeys("abcde", "item"),
                {"u": list("abab")},
                events,
                [str(t.date()) for t in days],
                root,
            )
            torch.save(self.codes[:5], root / "pq.pt")
            args = SimpleNamespace(
                dataset="mind",
                seed=7,
                width=32,
                epochs=1,
                ft_epochs=1,
                batch=2,
                lr=0.001,
                ft_lr=0.0003,
                out=d,
            )
            cpu = torch.device("cpu")
            train, test, limits = read_data(root, cpu)
            for variant in ["pq", "atomic"]:
                run_variant(args, variant, train, test, limits, root, cpu)
                out = root / "7" / variant
                self.assertEqual(len(list(out.glob("*.json"))), 7)
                for k, n in [
                    ("p1-base", 3),
                    ("p2-ft", 1),
                    ("p2-retrain", 4),
                    ("p3-ft", 1),
                    ("p3-retrain", 5),
                ]:
                    record = json.loads((out / f"{k}.json").read_text())
                    self.assertEqual(record["train"]["targets"], n)
                    self.assertEqual(record["new"]["n"], 1)

    def test_time_and_pack(self):
        with tempfile.TemporaryDirectory() as d:
            keys = list("abcde")
            events = [
                (datetime(2020, 1, t), "u", [k], [k])
                for t, k in zip([1, 1, 2, 3], "bcde")
            ]
            build(
                dict.fromkeys(keys, "item"),
                {"u": ["a"] * 42},
                events,
                ["2020-01-01", "2020-01-02", "2020-01-03"],
                Path(d),
            )
            rows = np.loadtxt(Path(d) / "1.tsv", dtype=int)
            np.testing.assert_array_equal(rows[0, :W], rows[1, :W])
            self.assertTrue((rows[:, W + 1] == 3).all())
            h = np.loadtxt(Path(d) / "0.tsv", dtype=int)
            train = training_rows(h, True)
            self.assertEqual((train[:, W:] >= 0).sum(), 41)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
