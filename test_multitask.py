import unittest

import torch
from torch.nn import functional as F

from encode import address
from multitask import ALIGN, REC, MultiTiger, shuffle_semantics


class Tasks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.codes = torch.cat(
            [torch.randint(0, 256, (19, 4), dtype=torch.uint8), address(0, 19)], 1
        )
        self.x = torch.tensor([[1, 2, 3], [0, 5, -1]])
        self.y = torch.tensor([[2, 3, 1], [5, 4, -1]])

    def make(self, name="mixed", alpha=0.2):
        return MultiTiger(
            self.codes if name != "atomic" else None,
            n_items=19,
            width=32,
            objective=name,
            alpha=alpha,
        )

    def test_prefix_and_visibility(self):
        model = self.make().eval()
        self.assertEqual(len(model.t5.block), 4)
        values = []
        hook = model.t5.register_forward_pre_hook(
            lambda m, a, k: values.append(k["inputs_embeds"].detach()), with_kwargs=True
        )
        out = model(self.x)
        align = model.align_logits(self.codes[:3, 4:])
        hook.remove()
        self.assertEqual(values[0].shape, (2, 25, 32))
        self.assertEqual(values[1].shape, (3, 5, 32))
        self.assertFalse(torch.equal(values[0][0, 0], values[1][0, 0]))
        for vector, key in zip(values, [REC, ALIGN]):
            torch.testing.assert_close(vector[0, 0], model.task_ids.weight[key])
        full = model.t5(inputs_embeds=values[0]).last_hidden_state
        torch.testing.assert_close(out, full[:, [8, 16, 24]])
        torch.testing.assert_close(
            model(self.x[:, :2]), out[:, :2], atol=1e-5, rtol=1e-5
        )
        self.assertEqual(align.shape, (3, 4, 256))
        model.codes[:, :4].zero_()
        torch.testing.assert_close(align, model.align_logits(self.codes[:3, 4:]))

    def test_backward(self):
        for name in ("atomic", "token", "item", "mixed"):
            model = self.make(name, 0 if name == "atomic" else 0.2)
            loss = model.loss(self.x, self.y, 10)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(model.task_ids.weight.grad[REC].norm(), 0.0)
            if name != "atomic":
                self.assertGreater(model.task_ids.weight.grad[ALIGN].norm(), 0.0)
                self.assertGreater(model.align_head.weight.grad.norm(), 0.0)

    def test_exact_item_and_mixed(self):
        logits = torch.randn(4, 8, 256, requires_grad=True)
        labels = torch.arange(4)
        mat = torch.stack(
            [
                sum(logits[:, j, int(c)] for j, c in enumerate(row))
                for row in self.codes[:11]
            ],
            1,
        )
        item = F.cross_entropy(mat, labels)
        tok = F.cross_entropy(logits.flatten(0, 1), self.codes[labels].long().flatten())
        for name, truth in [
            ("token", tok),
            ("item", item),
            ("mixed", 0.5 * (tok + item)),
        ]:
            actual = self.make(name).rec_loss(logits, labels, 11)
            torch.testing.assert_close(actual, truth)
            torch.testing.assert_close(
                torch.autograd.grad(actual, logits, retain_graph=True)[0],
                torch.autograd.grad(truth, logits, retain_graph=True)[0],
            )

    def test_rec_pair_shares_initialization_and_dropout_stream(self):
        torch.manual_seed(2026)
        base = self.make(alpha=0)
        torch.manual_seed(2026)
        paired = self.make(alpha=0.2)
        for k, v in base.state_dict().items():
            torch.testing.assert_close(v, paired.state_dict()[k])
        torch.manual_seed(93)
        baseline = base.loss(self.x, self.y, 7)
        next_draw = torch.rand(10)
        torch.manual_seed(93)
        with_aux = paired.loss(self.x, self.y, 7)
        torch.testing.assert_close(next_draw, torch.rand(10))
        self.assertGreater(with_aux.item(), baseline.item())
        paired.eval()
        before = paired(self.x)
        with torch.no_grad():
            paired.task_ids.weight[ALIGN].fill_(99)
            paired.align_head.weight.zero_()
        torch.testing.assert_close(before, paired(self.x))

    def test_no_future_item_in_loss(self):
        for obj in ("token", "item", "mixed"):
            model = self.make(obj).eval()
            before = model.loss(self.x, self.y, 7)
            with torch.no_grad():
                model.codes[7:].fill_(255)
            torch.testing.assert_close(before, model.loss(self.x, self.y, 7))

    def test_shuffle(self):
        limits = [7, 10, 15, 19]
        alt = shuffle_semantics(self.codes, limits, 2026)
        self.assertFalse(torch.equal(alt, self.codes))
        torch.testing.assert_close(alt[:, 4:], self.codes[:, 4:])
        for n in limits:
            self.assertEqual(
                sorted(alt[:n, :4].tolist()), sorted(self.codes[:n, :4].tolist())
            )


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
