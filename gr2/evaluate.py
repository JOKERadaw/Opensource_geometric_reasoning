"""Measure language transfer and answer sensitivity with no graph inputs to GR-2."""

import hashlib
import json
import random
from collections import Counter

import torch

from model import ROOT, VOCAB, encode
from reason import Reasoner, clean
from train import geo_targets, sentence


def signature(text):
    return tuple(VOCAB.get(w, 1) for w in clean(text))


def run(n=100):
    torch.set_num_threads(2)
    engine = Reasoner()
    payload = torch.load(ROOT / "gr2.pt", weights_only=True, map_location="cpu")
    rng = random.Random(payload["seed"])
    signatures = set()
    for _ in range(payload["steps"] * payload["batch"]):
        words, _ = sentence(rng)
        signatures.add(tuple(VOCAB.get(w, 1) for w in words))
    rng = random.Random(73491)
    metrics = {
        "checkpoint_sha256": hashlib.sha256((ROOT / "gr2.pt").read_bytes()).hexdigest(),
        "parameters": sum(
            p.numel() for key in ("reader", "geometry") for p in payload[key].values()
        ),
        "training_shapes": len(signatures),
        "geometry_correct": int((torch.tensor(engine.ops) == geo_targets()[-1]).sum()),
    }

    def answer(p, q):
        try:
            return engine.ask(p, q)["answer"]
        except ValueError:
            return "Rejected"

    # Test sentence-level generalization to fresh samples from the grammar.
    exact, novel, total = 0, 0, 0
    with torch.inference_mode():
        for i in range(20):
            rows = [sentence(rng) for _ in range(50)]
            out = engine.reader(encode([x for x, y in rows])).argmax(-1).tolist()
            for (x, y), pred in zip(rows, out):
                ok = pred[: len(x)] == y
                exact += int(ok)
                if tuple(VOCAB.get(w, 1) for w in x) not in signatures:
                    total += 1
                    novel += int(ok)
    metrics["sentence_tags"] = {
        "exact": exact,
        "n": 1000,
        "novel_exact": novel,
        "novel_n": total,
    }
    metrics["paired"] = []
    for depth in (2, 4, 8, 16):
        # Three disconnected paths to the same property. Rewire two arrows;
        # never change the inventory of words or the terminal statements.
        scores = Counter()
        for case in range(n):
            suffix = rng.randint(10000, 99999)
            person = rng.choice(["Rose", "Jae", "Zora", "Kit", "Noor", "Lin"])
            rows = [[f"type{suffix}x{j}d{d}" for d in range(depth)] for j in range(3)]
            positive = rng.choice([True, False])
            end = [positive, not positive, rng.choice([True, False])]
            k = rng.randrange(depth - 1)
            order = list(range(1 + depth * 3))
            rng.shuffle(order)
            q = f"Is {person} bright?"
            predictions = []
            for perm in [(0, 1, 2), (1, 0, 2), (0, 2, 1)]:
                lines = [f"{person} is a {rows[0][0]}"]
                for j, path in enumerate(rows):
                    for i, key in enumerate(path[:-1]):
                        other = rows[perm[j] if i == k else j][i + 1]
                        lines.append(f"Every {key} is a {other}")
                    lines.append(
                        f"Every {path[-1]} is " + ("" if end[j] else "not ") + "bright"
                    )
                p = ". ".join(lines[index] for index in order) + "."
                predictions.append(answer(p, q))
            a, b, c = [
                pred == str(gold)
                for pred, gold in zip(predictions, [positive, not positive, positive])
            ]
            scores.update(
                {
                    "original": a,
                    "flip": a and b,
                    "hold": a and c,
                    "all_three": a and b and c,
                    "rejections": predictions.count("Rejected"),
                }
            )
        metrics["paired"].append(dict(depth=depth, n=n, **scores))
    # New decorations and alternate syntactic structures. The expected label
    # follows by construction, independently of any GR-2 predictions.
    paraphrases = [
        "Every single {a} is also a {b}",
        "Any {a} is always a {b}",
        "Each {a} is indeed a {b}",
        "If something is a {a}, then it is also a {b}",
        "Everything that is a {a} is also a {b}",
        "Whenever something is a {a}, it is certainly a {b}",
        "A {a} is a {b}",
        "Every {a} is a {b}",
        "All things that are a {a} are a {b}",
        "If it is a {a} then it is a {b}",
        "Anything that is a {a} must be a {b}",
        "Being a {a} implies being a {b}",
    ]
    metrics["transfer"] = []
    for form in paraphrases:
        counts = Counter()
        for i in range(40):
            a, b = rng.sample(
                ["robin", "dove", "finch", "wren", "hawk", "swan", "raven", "kite"], 2
            )
            premise = form.format(a=a, b=b)
            label = ("True", "False", "Unknown", "Conflict")[i % 4]
            sentences = [
                premise,
                "Fia is a " + (a if label != "Unknown" else "vole"),
                "Every vole is shy",
            ]
            if label in ("True", "Conflict", "Unknown"):
                sentences.append(f"Every {b} is quiet")
            if label in ("False", "Conflict"):
                sentences.append(f"No {b} is quiet")
            rng.shuffle(sentences)
            pred = answer(". ".join(sentences), "Is Fia quiet?")
            counts.update(
                {"correct": int(pred == label), "rejections": int(pred == "Rejected")}
            )
        metrics["transfer"].append(
            dict(
                template=form,
                unseen=signature(premise) not in signatures,
                n=40,
                **counts,
            )
        )
    invisible = [row for row in metrics["transfer"] if row["unseen"]]
    metrics["new_wording"] = {
        k: sum(r[k] for r in invisible) for k in ("n", "correct", "rejections")
    }
    answers = []
    for line in (ROOT / "english_cases.jsonl").read_text().splitlines():
        case = json.loads(line)
        answers.append({**case, "prediction": answer(case["text"], case["q"])})
    metrics["handwritten"] = {
        "n": len(answers),
        "correct": sum(x["gold"] == x["prediction"] for x in answers),
        "rejections": sum(x["prediction"] == "Rejected" for x in answers),
        "cases": answers,
    }
    print(json.dumps(metrics, indent=2))
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    run()
