import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from multitask import MultiTiger
from period_report import contrasts
from period_split import cutoff
from period_train import CASES, MODELS, STAGES, select, training_set, validation
from prepare import WINDOW as W


class PeriodTests(unittest.TestCase):
    def test_matched_grid(self):
        self.assertEqual(
            set(CASES), {(d, s) for d in ("mind", "beauty") for s in range(2026, 2031)}
        )
        self.assertEqual(len(CASES) * len(STAGES) * len(MODELS), 150)
        rows = [
            {
                "dataset": "beauty",
                "period": 2,
                "strategy": "ft",
                "group": "all",
                "model": m,
                "seed": s,
                "n": 4,
                "ndcg10": v,
            }
            for m, values in (
                ("item", [0.25, 0.5]),
                ("atomic-rec", [0, 0]),
                ("rq4plus1", [0.5, 0.5]),
            )
            for s, v in enumerate(values)
        ]
        rows[-1], rows[-2] = rows[-2], rows[-1]
        diff, atomic, _ = contrasts(rows)
        self.assertEqual(
            (diff["wins"], diff["ties"], diff["ndcg_delta"]), (1, 1, 0.125)
        )
        self.assertAlmostEqual(diff["relative_pct"], 100 / 3)
        self.assertEqual(atomic["relative_pct"], "")
        for invalid in [rows[:-1], rows + [rows[0]], [*rows[:-1], dict(rows[-1], n=3)]]:
            with self.assertRaises(AssertionError):
                list(contrasts(invalid))

    def test_no_ties_cross(self):
        self.assertEqual(cutoff(list(range(10))), 2)
        self.assertEqual(cutoff([0] * 3 + list(range(1, 8))), 3)
        self.assertEqual(cutoff([0, 1, 1, 2, 3, 4, 5, 6, 7, 8]), 1)
        for invalid in ([3, 1], [0, 0, 0], []):
            with self.assertRaises(ValueError):
                cutoff(invalid)

    def test_only_completed_windows(self):
        data = [torch.tensor([[i]]) for i in range(3)]
        limits = [1, 2, 3, 4]
        self.assertEqual(training_set(data, limits, 1, "base").item(), 0)
        for p in (2, 3):
            self.assertEqual(training_set(data, limits, p, "ft").item(), p - 1)
            self.assertEqual(
                training_set(data, limits, p, "retrain").flatten().tolist(),
                list(range(p)),
            )

    def test_valid_cross_entropy_and_rank(self):
        data = torch.full((3, W + 4), -1, dtype=torch.long)
        data[:, 0] = 0
        data[1, 1] = 1
        data[:, W] = torch.tensor([2, 3, 4])
        data[:, W + 1] = torch.tensor([3, 6, 12])
        torch.manual_seed(1)
        for codes in (
            None,
            *(torch.randint(256, (12, n), dtype=torch.uint8) for n in (8, 5)),
        ):
            model = MultiTiger(
                codes,
                n_items=12,
                objective="item" if codes is not None else "atomic",
                alpha=0,
                width=16,
                layers=1,
            ).eval()
            actual, ranks = validation(model, data, 2, 12)
            direct = model.ranks(data[:, :W], data[:, W], data[:, W + 1], 12)
            np.testing.assert_array_equal(ranks, direct.numpy())
            loss = []
            for d in data:
                x = d[:W].view(1, -1)
                h = model(x)[0, int((x >= 0).sum()) - 1]
                w = model.t5.embed_tokens.weight
                if codes is None:
                    emb = w
                else:
                    emb = w[model.tokenize(torch.arange(12)[:, None])].sum(1)
                logits = emb[: int(d[W + 1])] @ h * model.scale
                loss.append(-logits.log_softmax(0)[d[W]].item())
            self.assertAlmostEqual(actual["valid_ce"], float(np.mean(loss)), places=5)

    def test_early_stop_and_restore(self):
        class Toy(torch.nn.Linear):
            def loss(self, x, y, limit):
                return (self(x) - y).square().mean()

        for ft, best, patience in [(True, 0, 5), (True, 2, 5), (False, 4, 10)]:
            with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                model = Toy(W, W)
                data = torch.ones(4, W * 2)
                saved = []

                def fake(model, *args, saved=saved, ft=ft, best=best):
                    epoch = len(saved) + int(not ft)
                    saved.append(model.weight.detach().clone())
                    return {"ndcg10": float(epoch >= best)}, np.array([epoch])

                with patch("period_train.validation", fake):
                    row = select(model, data, None, 3, 4, 2, 1e-3, 2026, ft, Path(tmp))
                self.assertEqual(row["best_epoch"], best)
                self.assertEqual(row["epochs"], best + patience)
                self.assertEqual(row["steps"], 2 * (best + patience))
                self.assertEqual(np.load(Path(tmp) / "valid.npy").item(), best)
                torch.testing.assert_close(model.weight, saved[best - int(not ft)])
