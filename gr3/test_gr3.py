"""Integration and counterfactual checks on the actual learned policy."""

import unittest
from unittest.mock import patch

import torch

from engine import EXAMPLE, GR3, QUESTION, Reasoner, graph, rollout
from policy import initial, observe, route


class GR3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.r = GR3()

    def test_trace_and_no_fallback(self):
        with patch.object(
            Reasoner, "solve", side_effect=AssertionError("GR-2 solver called")
        ):
            result = self.r.ask(EXAMPLE, QUESTION)
        self.assertEqual(result["summary"], "Ada is observant.")
        events = result["runs"][0]["events"]
        self.assertEqual(len(events), 6)
        self.assertEqual(
            [v["head"] for s in events for v in s["actions"] if v["action"] == "write"],
            ["patient", "botanist", "curious", "observant"],
        )
        self.assertTrue(events[-1]["halt"])
        self.assertEqual({s["index"] for s in result["proof"]}, {1, 2, 3, 4})

    def test_removed_evidence(self):
        for clause in EXAMPLE.split(". ")[:4]:
            reduced = EXAMPLE.replace(clause + ".", "")
            self.assertEqual(self.r.ask(reduced, QUESTION)["answer"], "Unknown")
        self.assertEqual(
            self.r.ask(EXAMPLE.replace("Leo is a sailor.", ""), QUESTION)["answer"],
            "True",
        )

    def test_negative_question_and_wrong_subject(self):
        p = "No fox is blue. Juno is a fox. Milo is blue."
        self.assertEqual(self.r.ask(p, "Is Juno blue?")["answer"], "False")
        self.assertEqual(self.r.ask(p, "Is Juno not blue?")["answer"], "True")

    def test_delayed_contradiction(self):
        result = self.r.ask(
            "Pip can fly. Pip is a penguin. All penguins are birds. No bird can fly.",
            "Can Pip fly?",
        )
        self.assertEqual(result["answer"], "Conflict")
        self.assertGreater(result["rounds"], 1)
        self.assertEqual(len(result["proof"]), 4)

    def test_cycles(self):
        p = "Every bird is a finch. Every finch is a bird. Ada is quiet."
        self.assertEqual(self.r.ask(p, "Is Ada a bird?")["answer"], "Unknown")
        self.assertEqual(
            self.r.ask(p + " Ada is a finch.", "Is Ada a bird?")["answer"], "True"
        )

    def test_budget_and_intervention(self):
        *clauses, q = self.r.read(EXAMPLE.rstrip(".").split(". ") + [QUESTION])
        g, _edges, _ = graph(clauses, q)
        net = self.r.net
        with self.assertRaises(RuntimeError):
            rollout(net, g, limit=1)
        # Disabling the distractor leaves the run unchanged.
        self.assertEqual(rollout(net, g, block_row=4)[0], 1)
        # Disabling the patient fact stalls the trace instead of silently
        # switching to a symbolic solver.
        with self.assertRaises(RuntimeError):
            rollout(net, g, block_row=2)
        mem = initial(g)
        for t in range(5):
            a, s, y = net(*observe(g, mem))
            self.assertEqual(s.argmax(-1).item(), 0)
            self.assertEqual(y.argmax(-1).item(), 0)
            mem = route(g, mem, a.argmax(-1))
        self.assertEqual(net(*observe(g, mem))[1].argmax(-1).item(), 1)

    def test_policy_check(self):
        passage = "Ari is a student. Every student is enrolled. Anyone who is enrolled and local is eligible. Nia is local."
        q = "Is Ari eligible?"
        z = self.r.ask(passage, q)
        self.assertEqual(z["answer"], "Unknown")
        self.assertEqual(len(z["gaps"]), 1)
        gap = z["gaps"][0]
        self.assertEqual(
            (gap["condition"], gap["index"], gap["satisfied"]),
            ("local", 3, ["enrolled"]),
        )
        self.assertEqual(gap["hypothesis"], "Ari is local.")
        self.assertEqual(
            self.r.ask(passage + " " + gap["hypothesis"], q)["answer"], "True"
        )
        self.assertEqual(self.r.ask(passage, q)["answer"], "Unknown")
        self.assertNotIn(
            "hypothesis", self.r.ask(passage + " Ari is not local.", q)["gaps"][0]
        )

    def test_who(self):
        z = self.r.ask(
            "Mira is a bird. All birds can swim. Dan is quiet. Luca is a bird.",
            "Who can swim?",
        )
        self.assertEqual(z["matches"], ["Luca", "Mira"])
        self.assertEqual(len(z["runs"]), 3)

    def test_depth_and_order(self):
        p = ["Iris is a kind0"] + [f"Every kind{i} is a kind{i + 1}" for i in range(35)]
        for order in (p, p[::-1]):
            z = self.r.ask(". ".join(order), "Is Iris a kind35?")
            self.assertEqual(z["answer"], "True")
            self.assertEqual(z["rounds"], 71)


if __name__ == "__main__":
    unittest.main()
