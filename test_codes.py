import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from codebook_report import audit_trace
from train_codes import finalize, health, make, score, settings


class TestCodes(unittest.TestCase):
    def test_collision_definitions(self):
        matrix = np.array(
            [[0, 0, 0, 0], [0, 0, 0, 0], [255, 1, 2, 3], [255, 1, 2, 4]], dtype=np.uint8
        )
        r = health(matrix)
        self.assertEqual(r["coll"], 0.25)
        self.assertEqual(r["shared"], 0.5)
        self.assertEqual(r["active"], [2, 2, 2, 3])
        self.assertAlmostEqual(r["ppl"][0], 2.0)
        self.assertEqual(r["unique"], 3)

    def test_either_metric_resets_patience(self):
        history = []
        for i, (loss, coll, loss_at, coll_at) in enumerate(
            [
                (3, 0.5, 1, 1),
                (2, 0.5, 2, 1),
                (3, 0.3, 2, 3),
                (4, 0.3, 2, 3),
                (5, 0.35, 2, 3),
            ],
            1,
        ):
            history.append(
                {
                    "epoch": i,
                    "loss": loss,
                    "coll": coll,
                    "best": {"loss": loss_at, "coll": coll_at},
                }
            )
        audit_trace(history, 2)
        with self.assertRaises(AssertionError):
            audit_trace(history[:-1], 2)

    def test_roundtrip(self):
        torch.manual_seed(3)
        x = torch.randn(340, 4096)
        for name in ["pqvae", "rqvae"]:
            for recipe in ["sinkhorn", "ema-reset"]:
                with (
                    self.subTest(name=name, recipe=recipe),
                    tempfile.TemporaryDirectory() as temp,
                ):
                    config = settings(name, recipe)
                    config["kmeans_iters"] = 1
                    model = make(name, config)
                    optim = torch.optim.AdamW(model.parameters())
                    output = model(x[:310], return_dict=True, is_last_train_step=True)
                    output.loss.backward()
                    optim.step()
                    codes, row = score(model, x[:310])
                    self.assertEqual(
                        model.config.assignment_strategy, config["assignment_strategy"]
                    )
                    self.assertTrue(np.isfinite(row["loss"]))
                    checkpoints = {
                        k: (1, {"digits": codes}, copy.deepcopy(model.state_dict()))
                        for k in ("coll", "loss")
                    }
                    stats = finalize(
                        Path(temp),
                        model,
                        checkpoints,
                        x,
                        [310, 320, 330, 340],
                        torch.zeros(4096),
                        torch.tensor(1.0),
                    )
                    self.assertEqual(stats["coll"]["stages"]["P3"]["catalog"]["n"], 340)
                    state = torch.load(Path(temp) / "coll.pt", weights_only=True)
                    restore = make(name, config)
                    restore.load_state_dict(state["model"])
                    np.testing.assert_array_equal(score(restore, x[:310])[0], codes)
                    del model, restore, optim, checkpoints, state, output


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
