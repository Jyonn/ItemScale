import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import torch

from conditional import folder
from prepare import WINDOW
from run import fit, warmup_cosine


class ScheduleTests(unittest.TestCase):
    def test_shape(self):
        for total, ratio, peak_step, peak, floor in (
            (1035, 0.10, 104, 1e-3, 1e-5),
            (163, 0.05, 8, 3e-4, 1e-6),
            (387, 0.05, 19, 3e-4, 1e-6),
            (3450, 0.10, 345, 5e-4, 1e-5),
            (489, 0.05, 24, 1e-4, 1e-6),
            (1161, 0.05, 58, 1e-4, 1e-6),
        ):
            rates = warmup_cosine(total, peak, floor, ratio)
            self.assertEqual(len(rates), total)
            self.assertEqual(rates[peak_step - 1], peak)
            self.assertEqual(rates[-1], floor)
            for i in range(peak_step):
                self.assertAlmostEqual(rates[i], (i + 1) * peak / peak_step)
            self.assertTrue(
                all(
                    a > b
                    for a, b in zip(
                        rates[peak_step - 1 : -1], rates[peak_step:], strict=True
                    )
                )
            )
        self.assertAlmostEqual(warmup_cosine(10, 1.0, 0.1, 0.2)[5], 0.55)
        with self.assertRaises(ValueError):
            warmup_cosine(1, 1, 0.1, 0.2)

    def test_actual_steps(self):
        class Toy(torch.nn.Linear):
            def loss(self, x, y, limit):
                return (self(x) - y).square().mean()

        original = torch.optim.AdamW.step
        observed = []

        def record(optimizer):
            observed.append(optimizer.param_groups[0]["lr"])
            return original(optimizer)

        data = torch.ones(5, WINDOW * 2)
        model = Toy(WINDOW, WINDOW)
        with (
            patch.object(torch.optim.AdamW, "step", record),
            redirect_stdout(io.StringIO()),
        ):
            for schedule in (
                None,
                {"floor": 1e-5, "warmup": 0.3},
                {"floor": 1e-6, "warmup": 0.05},
            ):
                observed.clear()
                stats = fit(model, data, 1, 2, 1e-3, 2, 2026, schedule=schedule)
                expected = (
                    warmup_cosine(6, 1e-3, **schedule) if schedule else [1e-3] * 6
                )
                self.assertEqual(observed, expected)
                self.assertEqual(stats["steps"], 6)
                self.assertEqual("peak_lr" in stats, bool(schedule))

    def test_separate_outputs(self):
        paths = {
            folder("mind", "parallel42", seed, name)
            for seed in (2026, 2027)
            for name in ("fixed", "cosine", "cosine-long")
        }
        self.assertEqual(len(paths), 6)
        self.assertEqual(
            str(folder("mind", "parallel42", 2026)), "runs/conditional/mind/parallel42"
        )
