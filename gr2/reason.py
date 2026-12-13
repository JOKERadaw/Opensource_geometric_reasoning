"""Read an English passage, saturate the evidence graph and cite the derivation."""

import argparse
import json
import re
from dataclasses import dataclass, replace

import torch

from model import STATES, VOCAB, encode, load, split


def lemma(w):
    irregular = {
        "men": "man",
        "women": "woman",
        "children": "child",
        "mice": "mouse",
        "geese": "goose",
        "teeth": "tooth",
        "feet": "foot",
        "wolves": "wolf",
        "leaves": "leaf",
        "knives": "knife",
        "sheep": "sheep",
        "buses": "bus",
        "flies": "fly",
        "ties": "tie",
    }
    if " " in w:
        return w
    if w in irregular:
        return irregular[w]
    if w in (
        "glass",
        "grass",
        "boss",
        "has",
        "gas",
        "news",
        "status",
        "campus",
        "bus",
        "cactus",
        "curious",
        "series",
        "species",
        "this",
        "tennis",
        "red",
        "blue",
    ):
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "sses", "xes", "oes", "zes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is", "ous")) and len(w) > 3:
        return w[:-1]
    return w


@dataclass(frozen=True)
class Clause:
    text: str
    name: str
    body: tuple
    heads: tuple
    score: float


def clean(text):
    words = split(text)
    if not words or len(words) > 32:
        raise ValueError("Use short sentences of at most 32 words each.")
    if set(words) & set(
        "or either unless neither only some might may probably sometimes most usually many often maybe perhaps few several without nobody none nothing".split()
    ):
        raise ValueError(
            "Please use definite statements and “and” rules. Alternatives, exceptions and uncertainty are outside this model’s grammar."
        )
    if words[0] in (
        "where",
        "why",
        "how",
        "who",
        "what",
        "which",
        "when",
    ) and text.endswith("?"):
        raise ValueError("Ask a yes/no question about a named individual.")
    if (
        words[0] not in VOCAB
        and words[0].endswith("s")
        and len(words) > 1
        and words[1] in ("are", "have", "can", "do")
    ):
        words.insert(0, "all")
    # Treat a short verb + object as a unary property, e.g. "needs care".
    folded = []
    k = 0
    while k < len(words):
        w = words[k]
        verb = lemma(w)
        if verb in (
            "need",
            "like",
            "love",
            "eat",
            "drink",
            "enjoy",
            "own",
            "wear",
            "play",
            "require",
            "prefer",
            "chase",
            "visit",
            "read",
            "speak",
            "study",
            "live",
            "make",
            "know",
            "carry",
        ) and k + 1 < len(words):
            j = k + 1
            if words[j] in ("a", "an", "the", "in"):
                j += 1
            if j < len(words) and words[j] not in VOCAB:
                folded.append(verb + " " + lemma(words[j]))
                k = j + 1
                continue
        folded.append(w)
        k += 1
    # "Robins sing" and "Robin sings" otherwise have identical anonymous
    # tokens. Use the determiner form for an individual with a finite verb.
    if (
        len(folded) == 2
        and folded[0] not in VOCAB
        and folded[1] not in VOCAB
        and (words[1].endswith("s") or not words[0].endswith("s"))
    ):
        folded.insert(0, "the")
    return folded


class Reasoner:
    def __init__(self, path=None):
        self.reader, geo = load(path) if path else load()
        with torch.inference_mode():
            self.ops = geo.table()
        self.cache = {}

    @torch.inference_mode()
    def read(self, sentences):
        # Use the same anonymized input signatures for arbitrary content words.
        rows = [clean(s) for s in sentences]
        shapes = [tuple(w if w in VOCAB else "x" for w in words) for words in rows]
        unseen = list(
            dict.fromkeys(shape for shape in shapes if shape not in self.cache)
        )
        if len(self.cache) > 4096:
            self.cache.clear()
            unseen = list(dict.fromkeys(shapes))
        for i in range(0, len(unseen), 64):
            block = unseen[i : i + 64]
            probs, tags = self.reader(encode(block)).softmax(-1).max(dim=-1)
            for shape, labels, conf in zip(block, tags.tolist(), probs.tolist()):
                self.cache[shape] = (labels[: len(shape)], conf[: len(shape)])
        out = []
        for text, words, shape in zip(sentences, rows, shapes):
            labels, probs = self.cache[shape]
            names = []
            heads = []
            body = []
            for w, tag in zip(words, labels):
                if tag == 1:
                    names.append(w)
                if tag in (2, 3):
                    heads.append((lemma(w), tag == 3))
                if tag in (4, 5):
                    body.append((lemma(w), tag == 5))
            if (
                len(names) > 1
                or not heads
                or bool(names) == bool(body)
                or any(t and w in VOCAB for w, t in zip(words, labels))
            ):
                raise ValueError(
                    f"I could not read “{text}”. Try one fact or one rule per sentence."
                )
            if any(
                w not in VOCAB and not t and w != "object"
                for w, t in zip(words, labels)
            ):
                raise ValueError(
                    f"Unrecognized wording in “{text}”. Use one-word names and properties."
                )
            out.append(
                Clause(
                    text,
                    names[0] if names else "",
                    tuple(body),
                    tuple(heads),
                    min(probs),
                )
            )
        return out

    def ask(self, passage, question):
        if (
            not isinstance(passage, str)
            or not isinstance(question, str)
            or len(passage) + len(question) > 12000
        ):
            raise ValueError("Use a short passage and one question.")
        statements = [s.strip() for s in re.split(r"[.!;\n]+", passage) if s.strip()]
        if not 1 <= len(statements) <= 100 or not question.strip():
            raise ValueError("Enter 1–100 statements and one yes/no question.")
        if "?" in passage or re.search(r"[?!.;\n]", question.strip().rstrip("?.")):
            raise ValueError("Put a single question in the question field.")
        question = question.strip()
        who = re.match(r"^who\s+(.+)$", question, re.IGNORECASE)
        # Reuse the same neural query parser for one anonymous subject.
        parsed = "the subject " + who[1] if who else question
        *facts, q = self.read(statements + [parsed])
        if who:
            q = replace(q, text=question)
        if not q.name or len(q.heads) != 1 or q.body:
            raise ValueError("Ask about one named individual and one property.")
        if not who:
            return self.solve(facts, q)
        names = sorted({c.name for c in facts if c.name})
        if not names:
            raise ValueError("Provide at least one fact about a named individual.")
        items = [self.solve(facts, replace(q, name=name)) for name in names]
        matches = [
            name.capitalize()
            for name, item in zip(names, items)
            if item["answer"] == "True"
        ]
        conflicts = [
            name.capitalize()
            for name, item in zip(names, items)
            if item["answer"] == "Conflict"
        ]
        summary = (
            ", ".join(matches) + "."
            if matches
            else "No unambiguous match follows from these facts."
        )
        if conflicts:
            summary += " Conflicting evidence for " + ", ".join(conflicts) + "."
        result = items[0].copy()
        result["reading"][-1]["subject"] = "who"
        result.update(
            answer="Matches",
            summary=summary,
            matches=matches,
            conflicts=conflicts,
            rounds=max(item["rounds"] for item in items),
            proof=[
                dict(step, subject=name.capitalize())
                for name, item in zip(names, items)
                if item["answer"] in ("True", "Conflict")
                for step in item["proof"]
            ],
        )
        return result

    def solve(self, clauses, q):
        # Each rule concerns a single individual, so only ground the query name.
        merge, conjunction, negate, support = self.ops
        values = {}
        proof = {}
        rules = []

        def add(pred, neg, idx, parents, depth):
            bit = negate[1][0] if neg else 1
            prev = values.get(pred, 0)
            after = merge[prev][bit]
            if after == prev:
                return False
            values[pred] = after
            proof[(pred, neg)] = (idx, parents, depth)
            return True

        for idx, c in enumerate(clauses):
            if c.name == q.name:
                for pred, neg in c.heads:
                    add(pred, neg, idx, (), 0)
            if c.body:
                rules.append((idx, c))
        rounds = 0
        # The controller stops at a fixed point. Each productive round adds evidence.
        for depth in range(1, 1 + 2 * sum(len(c.heads) for c in clauses) + 1):
            previous = values.copy()
            changed = False
            for idx, c in rules:
                signal = 1
                for pred, neg in c.body:
                    v = previous.get(pred, 0)
                    if neg:
                        v = negate[v][0]
                    signal = conjunction[signal][v]
                if support[signal][0] == 1:
                    for pred, neg in c.heads:
                        changed = add(pred, neg, idx, c.body, depth) or changed
            if not changed:
                break
            rounds = depth
        else:
            raise RuntimeError("Evidence updates did not stabilize.")
        key, negative = q.heads[0]
        state = values.get(key, 0)
        if negative:
            state = negate[state][0]
        trace = []
        seen = set()

        def visit(lit):
            if lit in seen or lit not in proof:
                return
            seen.add(lit)
            idx, parents, depth = proof[lit]
            for p in parents:
                visit(p)
            trace.append(
                {
                    "sentence": clauses[idx].text,
                    "index": idx + 1,
                    "depth": depth,
                    "literal": ("not " if lit[1] else "") + lit[0],
                }
            )

        visit((key, negative))
        visit((key, not negative))
        # Plain-English rendering is deterministic and stays tied to the query.
        name = q.name.capitalize()
        summary = [
            f"The facts do not settle the question about {name}.",
            f"The claim about {name} follows from the passage.",
            f"The opposite claim about {name} follows from the passage.",
            f"The passage supports both answers about {name}.",
        ][state]
        words = split(q.text)
        if (
            words
            and words[0] in ("is", "was", "can", "does", "did")
            and q.name in words[1:3]
        ):
            at = words.index(q.name)
            subject = ("The " + q.name) if "the" in words[:at] else name
            tail = " ".join(w for w in words[at + 1 :] if w != "not")
            auxiliary = words[0]
            if state in (1, 2) and tail:
                negated = negative != (state == 2)
                verb = auxiliary + (" not" if negated else "")
                if auxiliary == "can" and negated:
                    verb = "cannot"
                summary = f"{subject} {verb} {tail}."
            elif state == 0:
                summary = f"There is no proof either way for “{q.text.rstrip('?')}?”"
            elif state == 3:
                summary = (
                    f"The rules support both yes and no for “{q.text.rstrip('?')}?”"
                )

        def describe(c):
            fmt = lambda v: ("not " if v[1] else "") + v[0]
            return {
                "sentence": c.text,
                "subject": c.name or "any individual",
                "conditions": list(map(fmt, c.body)),
                "conclusions": list(map(fmt, c.heads)),
                "min_tag_score": round(c.score, 4),
            }

        return {
            "answer": STATES[state],
            "summary": summary,
            "proof": trace,
            "rounds": rounds,
            "reading": [describe(c) for c in clauses + [q]],
            "caution": any(c.score < 0.80 for c in clauses + [q]),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "text",
        nargs="?",
        default="Mira is a robin. All robins are birds. Every bird can fly. Can Mira fly?",
    )
    a = p.parse_args()
    torch.set_num_threads(2)
    s = re.split(r"(?<=[.!])\s+|\n+", a.text.strip())
    print(json.dumps(Reasoner().ask(" ".join(s[:-1]), s[-1]), indent=2))
