"""Neural policy rollout on GR-2's parsed English. The teacher is never imported."""

import argparse
import json
import sys
from dataclasses import replace

import torch

from policy import (
    REQUEST,
    ROOT,
    WRITE,
    Graph,
    initial,
    load_policy,
    observe,
    route,
)

sys.path.insert(0, str(ROOT.parent / "gr2"))
from model import STATES, Reader, split
from reason import Reasoner


def graph(clauses, q):
    # Allocate separate addresses for positive and negative propositions.
    word, neg = q.heads[0]
    vocab = {(word, neg): 0, (word, not neg): 1}

    def address(lit):
        return vocab.setdefault(lit, len(vocab))

    edges = [(idx, c, head) for idx, c in enumerate(clauses) for head in c.heads]
    size = max(2, max(len(c.body) for _, c, _ in edges))
    heads = [address(h) for _, c, h in edges]
    bodies = [
        [address(v) for v in c.body] + [-1] * (size - len(c.body)) for _, c, _ in edges
    ]
    kinds = [2 if not c.name else int(c.name == q.name) for _, c, _ in edges]
    return (
        Graph(
            torch.tensor([heads]),
            torch.tensor([bodies]),
            torch.tensor([kinds]),
            len(vocab),
        ),
        edges,
        list(vocab),
    )


def pretty(lit):
    return ("not " if lit[1] else "") + lit[0]


@torch.inference_mode()
def rollout(net, g, limit=None, block_row=None):
    """Pure free-running prediction, including learned STOP. No symbolic fallback."""
    mem = initial(g)
    history = []
    # Emergency limit for a malfunctioning checkpoint, never an answer rule.
    for _ in range(limit if limit is not None else 2 * g.count + 3):
        scores, stop, answer = net(*observe(g, mem))
        p = float(stop.softmax(-1)[0, 1])
        if stop.argmax(-1).item() == 1:
            return answer.argmax(-1).item(), history, p
        chosen = scores.argmax(-1)
        if block_row is not None:
            chosen[0, block_row] = 0
        history.append((chosen[0].tolist(), p))
        mem = route(g, mem, chosen)
    raise RuntimeError("The controller did not issue STOP before the safety limit.")


def explain(clauses, q, g, edges, history, p_stop):
    """Reconstruct provenance from the actions *after* the answer is fixed."""
    writes = {}
    events = []
    for step, (chosen, p) in enumerate(history, 1):
        selections = []
        for i, act in enumerate(chosen):
            if not act:
                continue
            idx, c, head = edges[i]
            if act == WRITE and head not in writes:
                writes[head] = (idx, step, c)
            selections.append(
                {
                    "action": "request" if act == REQUEST else "write",
                    "index": idx + 1,
                    "head": pretty(head),
                    "body": [pretty(v) for v in c.body],
                }
            )
        events.append({"step": step, "stop_score": round(p, 6), "actions": selections})
    events.append(
        {
            "step": len(events) + 1,
            "stop_score": round(p_stop, 6),
            "actions": [],
            "halt": True,
        }
    )
    proof = []
    seen = set()

    def visit(lit):
        if lit not in writes or lit in seen:
            return
        seen.add(lit)
        idx, t, c = writes[lit]
        for arg in c.body:
            visit(arg)
        proof.append(
            {
                "index": idx + 1,
                "step": t,
                "sentence": c.text,
                "literal": pretty(lit),
                "premises": [pretty(v) for v in c.body],
            }
        )

    word, neg = q.heads[0]
    visit((word, neg))
    visit((word, not neg))
    return proof, events


def summary(q, state):
    name = q.name.capitalize()
    words = split(q.text)
    if state == 0:
        return "The passage gives insufficient evidence to answer either way."
    if state == 3:
        return "The passage supports both the claim and its opposite."
    if (
        words
        and words[0] in ("is", "was", "can", "does", "did")
        and q.name in words[1:3]
    ):
        at = words.index(q.name)
        subject = "The " + q.name if "the" in words[:at] else name
        tail = " ".join(w for w in words[at + 1 :] if w != "not")
        neg = q.heads[0][1] != (state == 2)
        aux = words[0]
        if neg:
            aux = "cannot" if aux == "can" else aux + " not"
        if tail:
            return f"{subject} {aux} {tail}."
    return (
        "The evidence supports this claim."
        if state == 1
        else "The evidence contradicts this claim."
    )


class GR3(Reasoner):
    def __init__(self, path=ROOT / "policy.pt", reader=None):
        # Deliberately skip GR-2's geometry and solver initialization.
        if reader is None:
            reader = Reader()
            payload = torch.load(
                ROOT.parent / "gr2" / "gr2.pt", weights_only=True, map_location="cpu"
            )
            reader.load_state_dict(payload["reader"])
        self.reader = reader.eval()
        self.cache = {}
        self.net = load_policy(path)
        self.runs = []

    def read(self, sentences):
        clauses = super().read(sentences)
        # Bare "X can fly" is ambiguous after GR-2 anonymizes X. For
        # an attested individual use the reader's definite subject form.
        names = {c.name for c in clauses if c.name}
        for i, c in enumerate(clauses):
            words = split(c.text)
            if (
                not c.name
                and len(words) >= 3
                and words[1] == "can"
                and (
                    words[0] in names
                    or (c.text[0].isupper() and not words[0].endswith("s"))
                )
            ):
                candidate = super().read(["the " + c.text])[0]
                if candidate.name == words[0]:
                    clauses[i] = replace(candidate, text=c.text)
        return clauses

    def ask(self, passage, question):
        self.runs = []
        # GR-2 supplies input checks, sentence tagging, and per-name dispatch for Who.
        result = super().ask(passage, question)
        result["runs"] = self.runs
        if result["answer"] == "Matches":
            result["gaps"] = []
        return result

    def gaps(self, clauses, q, edges, history):
        # Post-hoc explanation. No label or proof is changed by a what-if.
        writes = set()
        requested = {}
        for actions, _ in history:
            for a, (i, c, head) in zip(actions, edges):
                if a == WRITE:
                    writes.add(head)
                if a == REQUEST:
                    for arg in c.body:
                        requested.setdefault(arg, i)
        missing = []
        for (word, neg), i in requested.items():
            if (word, neg) in writes:
                continue
            item = {
                "condition": pretty((word, neg)),
                "sentence": clauses[i].text,
                "index": i + 1,
                "satisfied": [pretty(x) for x in clauses[i].body if x in writes],
            }
            # Offer only a round-tripped, single-fact addition that actually
            # changes the prediction. Skip explicit opposites and avoid guesses
            # about an intermediate conclusion with a supporting rule of its own.
            if (
                len(missing) < 6
                and len(clauses) < 100
                and not any(
                    (word, neg) in c.heads
                    and c.body
                    or (word, not neg) in c.heads
                    and c.name == q.name
                    for c in clauses
                )
            ):
                proposal = f"{q.name.capitalize()} is {item['condition']}"
                try:
                    candidate = self.read([proposal])[0]
                    if candidate.name == q.name and candidate.heads == ((word, neg),):
                        trial = graph(clauses + [candidate], q)[0]
                        result = rollout(self.net, trial)[0]
                        if result in (1, 2):
                            item.update(
                                hypothesis=proposal + ".", would_answer=STATES[result]
                            )
                except (ValueError, RuntimeError):
                    pass
            missing.append(item)
        return missing

    def solve(self, clauses, q):
        g, edges, _ = graph(clauses, q)
        state, history, p = rollout(self.net, g)
        proof, events = explain(clauses, q, g, edges, history, p)
        self.runs.append({"subject": q.name, "events": events, "answer": STATES[state]})
        reading = [
            {
                "sentence": c.text,
                "subject": c.name or "any individual",
                "conditions": list(map(pretty, c.body)),
                "conclusions": list(map(pretty, c.heads)),
                "min_tag_score": round(c.score, 4),
            }
            for c in clauses + [q]
        ]
        return {
            "answer": STATES[state],
            "proof": proof,
            "summary": summary(q, state),
            "gaps": self.gaps(clauses, q, edges, history) if state == 0 else [],
            "reading": reading,
            "caution": any(c.score < 0.80 for c in clauses + [q]),
            "rounds": len(history),
        }


EXAMPLE = "Ada is a botanist. Every botanist is curious. Ada is patient. Anyone who is curious and patient is observant. Leo is a sailor."
QUESTION = "Is Ada observant?"
if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--passage", default=EXAMPLE)
    p.add_argument("--question", default=QUESTION)
    args = p.parse_args()
    print(json.dumps(GR3().ask(args.passage, args.question), indent=2))
