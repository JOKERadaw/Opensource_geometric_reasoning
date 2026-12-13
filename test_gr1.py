import unittest
from pathlib import Path

import numpy as np
import torch

from gr1 import GR1, load
from predict import parse, predict
from tasks import batch, examples, simulate
from train import losses

torch.set_num_threads(2)


class Test(unittest.TestCase):
    def test_sizes_and_gradients(self):
        net = GR1()
        self.assertEqual(
            sum(p.numel() for p in net.parameters() if p.requires_grad), 25000000
        )
        x, y = batch(np.random.default_rng(42), 3, 3)
        out, states, _attn = net(*x)
        self.assertEqual(states.shape, (9, 4, 3))
        self.assertTrue(
            torch.allclose(states.sum(-1), torch.ones_like(states[:, :, 0]), atol=1e-5)
        )
        losses(out, states, y, True).backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(p.grad.abs().max().item(), 0, name)

    def test_edit_contract(self):
        for d in (1, 4, 16):
            rows, q, y = examples(np.random.default_rng(13), 40, d, heldout=True)
            self.assertGreaterEqual(rows[:, :, :2].min(), 256)
            for i in range(0, len(q), 3):
                self.assertNotEqual(y[i, -1], y[i + 1, -1])
                self.assertTrue((y[i] == y[i + 2]).all())
                for j in (i + 1, i + 2):
                    self.assertTrue((rows[i, :, ::2] == rows[j, :, ::2]).all())
                    self.assertEqual((rows[i, :, 1] != rows[j, :, 1]).sum(), 2)
                    self.assertEqual(sorted(rows[i, :, 1]), sorted(rows[j, :, 1]))
                    self.assertEqual(simulate(rows[j][::-1], q[j], d), y[j].tolist())

    def test_parse(self):
        with self.assertRaises(ValueError):
            parse("A copies A", "A", 2)
        with self.assertRaises(ValueError):
            parse("A is true\nA is false", "A", 1)
        with self.assertRaises(ValueError):
            parse("A copies B\nB is true", "A", 2)

    @unittest.skipUnless(Path("geo/model.pt").exists(), "needs checkpoint")
    def test_learned_semantics(self):
        net = load("geo/model.pt")
        with torch.inference_mode():
            maps = net.operators()
        for phrase, invert in [("copies", False), ("inverts", True)]:
            for leaf in ["True", "False", "Unknown"]:
                text = f"X {phrase} Y\nY is {leaf}"
                expected = (
                    {"True": "False", "False": "True", "Unknown": "Unknown"}[leaf]
                    if invert
                    else leaf
                )
                self.assertEqual(predict(net, text, "X", 1, maps)["answer"], expected)
        text = Path("example.txt").read_text()
        for s in [text, "\n".join(reversed(text.splitlines()))]:
            self.assertEqual(predict(net, s, "Mira", 3, maps)["answer"], "True")
        self.assertEqual(
            predict(
                net, text.replace("Vek inverts Ral", "Vek inverts Kes"), "Mira", 3, maps
            )["answer"],
            "False",
        )


if __name__ == "__main__":
    unittest.main()
