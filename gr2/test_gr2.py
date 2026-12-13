"""Regression tests for the shipped reader, evidence operations and controller."""

import unittest

import torch

from reason import Reasoner
from train import geo_targets


class EnglishTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.r = Reasoner()

    def test_geometry(self):
        self.assertEqual(self.r.ops, geo_targets()[-1].tolist())

    def test_intervention(self):
        p = "Mira is a Vek. Every Vek is a Ral. Every Ral glows. No Kes glows."
        self.assertEqual(self.r.ask(p, "Does Mira glow?")["answer"], "True")
        self.assertEqual(
            self.r.ask(p.replace("is a Ral", "is a Kes"), "Does Mira glow?")["answer"],
            "False",
        )
        self.assertEqual(
            self.r.ask(p.replace("Kes", "Pin"), "Does Mira glow?")["answer"], "True"
        )

    def test_joint(self):
        p = "Ada is a botanist. Every botanist is curious. Ada is patient. Anyone who is curious and patient is observant. Leo is a sailor."
        z = self.r.ask(p, "Is Ada observant?")
        self.assertEqual(z["answer"], "True")
        self.assertEqual([x["index"] for x in z["proof"]], [1, 2, 3, 4])
        self.assertEqual(
            self.r.ask(
                p.replace("Ada is patient", "Leo is patient"), "Is Ada observant?"
            )["answer"],
            "Unknown",
        )

    def test_open_world(self):
        self.assertEqual(
            self.r.ask("Tia is young. All artists are young.", "Is Tia an artist?")[
                "answer"
            ],
            "Unknown",
        )
        self.assertEqual(
            self.r.ask("Tia is young. Tia is not young.", "Is Tia young?")["answer"],
            "Conflict",
        )
        self.assertEqual(
            self.r.ask("Tia is young. Tia is not young.", "Is Tia fast?")["answer"],
            "Unknown",
        )

    def test_stop(self):
        z = self.r.ask(
            "All finches are birds. Every bird is a finch. Leo is a bird.",
            "Is Leo a finch?",
        )
        self.assertEqual((z["answer"], z["rounds"]), ("True", 1))

    def test_names(self):
        z = self.r.ask(
            "Mira is a bird. All birds can swim. Dan is quiet. Luca is a bird.",
            "Who can swim?",
        )
        self.assertEqual(z["matches"], ["Luca", "Mira"])

    def test_negative(self):
        z = self.r.ask("Pip is a penguin. No penguin can fly.", "Can Pip fly?")
        self.assertEqual(z["answer"], "False")
        self.assertEqual(
            self.r.ask("Pip isn't a penguin.", "Is Pip a penguin?")["answer"], "False"
        )

    def test_invalid(self):
        for p, q in [
            ("", "Is Dan tall?"),
            ("Dan is tall or short.", "Is Dan tall?"),
            ("Dan is tall.", "Why is Dan tall?"),
        ]:
            with self.assertRaises(ValueError):
                self.r.ask(p, q)


if __name__ == "__main__":
    unittest.main()
