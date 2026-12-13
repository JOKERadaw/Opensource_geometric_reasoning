"""Reproducible tests. Oracle and target functions are used for scoring alone."""

import hashlib
import json
import random
from collections import Counter

import torch

from engine import EXAMPLE, GR3, QUESTION, Reasoner
from fit import teach
from policy import ROOT, Graph, initial, load_policy, observe, route


def challenge(n, width, arity):
    # A different distribution from training, including wider conjunctions.
    atoms = 32
    dst = torch.randint(atoms, (n, width))
    src = torch.randint(atoms, (n, width, arity))
    kind = torch.randint(6, (n, width)).clamp(max=2)
    src[kind != 2] = -1
    arities = torch.randint(1, arity + 1, (n, width))
    src[torch.arange(arity)[None, None, :] >= arities[:, :, None]] = -1
    # Ensure incoming evidence on both query polarities is common.
    dst[:, 0] = 0
    dst[:, 1] = 1
    return Graph(dst, src, kind, atoms)


def closure(g):
    # Independent exhaustive, query-agnostic forward reference.
    results = []
    for heads, bodies, kinds in zip(g.head.tolist(), g.body.tolist(), g.kind.tolist()):
        rules = [
            (h, [x for x in args if x >= 0])
            for h, args, k in zip(heads, bodies, kinds)
            if k != 0
        ]
        known = set()
        while True:
            new = {h for h, args in rules if set(args) <= known} - known
            if not new:
                break
            known.update(new)
        results.append(int(0 in known) + 2 * int(1 in known))
    return torch.tensor(results)


@torch.inference_mode()
def score(net, graphs):
    stat = Counter()
    for g in graphs:
        expected = closure(g)
        mem = initial(g)
        live = torch.ones(len(g.head), dtype=torch.bool)
        sequence = live.clone()
        halt_match = live.clone()
        outputs = torch.full_like(expected, -1)
        for t in range(2 * g.count + 3):
            obs = observe(g, mem)
            a, s, y = (z.argmax(-1) for z in net(*obs))
            ref, ref_stop, _ = teach(obs)
            halt_match[live] &= s[live] == ref_stop[live]
            sequence[live] &= (a[live] == ref[live]).all(-1) & halt_match[live]
            done = live & s.bool()
            outputs[done] = y[done]
            live = live & ~done
            if not live.any():
                break
            mem = route(g, mem, a)
        stat.update(
            {
                "n": len(live),
                "answers": int((outputs == expected).sum()),
                "halted": int((~live).sum()),
                "stop_match": int((halt_match & ~live).sum()),
                "exact_actions_and_stop": int((sequence & ~live).sum()),
            }
        )
    return dict(stat)


def exchange(rng, d):
    # All three paths end at the queried property. Swaps preserve every word count.
    nodes = [
        [f"kind{rng.randrange(10000)}x{row}d{i}" for i in range(d)] for row in range(3)
    ]
    p = bool(rng.getrandbits(1))
    polarity = [p, not p, not p]
    switch = rng.randrange(d - 1)
    order = list(range(3 * d + 2))
    rng.shuffle(order)

    def render(perm):
        sentences = [f"Mira is a {nodes[0][0]}", "Zora is patient"]
        for j, path in enumerate(nodes):
            for i, src in enumerate(path[:-1]):
                dst = nodes[perm[j] if i == switch else j][i + 1]
                sentences.append(f"Every {src} is a {dst}")
            sentences.append(
                f"Every {path[-1]} is " + ("" if polarity[j] else "not ") + "bright"
            )
        return [sentences[i] for i in order]

    return [render(perm) for perm in [(0, 1, 2), (1, 0, 2), (0, 2, 1)]], p


def english(model, rng, intervene):
    chooser = random.Random(938)
    out = {}
    for d in (2, 4, 8, 16, 30):
        counts = Counter()
        for _ in range(30):
            variants, p = exchange(rng, d)
            a, b, c = [model.ask(". ".join(seq), "Is Mira bright?") for seq in variants]
            counts.update(
                {
                    "n": 1,
                    "all_three": int(
                        [r["answer"] for r in (a, b, c)] == [str(p), str(not p), str(p)]
                    ),
                    "rounds_total": a["rounds"],
                }
            )
            if intervene:
                # Delete a randomly selected cited source, or a matched uncited source.
                hits = {x["index"] - 1 for x in a["proof"]}
                rest = set(range(len(variants[0]))) - hits
                for pool, goal, title in [
                    (hits, "Unknown", "cited_deletion_unknown"),
                    (rest, a["answer"], "uncited_deletion_stable"),
                ]:
                    if not pool:
                        continue
                    idx = chooser.choice(sorted(pool))
                    reduced = ". ".join(
                        v for i, v in enumerate(variants[0]) if i != idx
                    )
                    pred = model.ask(reduced, "Is Mira bright?")
                    counts[title] += int(pred["answer"] == goal)
        out[str(d)] = dict(counts)
    return out


def handwritten(model):
    counts = Counter()
    for line in (ROOT.parent / "gr2" / "english_cases.jsonl").read_text().splitlines():
        case = json.loads(line)
        try:
            prediction = model.ask(case["text"], case["q"])["answer"]
        except ValueError:
            prediction = "Rejected"
        counts.update(
            {
                "n": 1,
                "correct": int(case["gold"] == prediction),
                "rejected": int(prediction == "Rejected"),
            }
        )
    return dict(counts)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(9177)
    graphs = [challenge(50, 56, 2) for _ in range(20)]
    wider = [challenge(50, 80, 4) for _ in range(20)]
    results = {"seeds": {}}
    for path in ("policy.pt", "policy-73.pt", "policy-109.pt"):
        model = load_policy(ROOT / path)
        seed = torch.load(ROOT / path, map_location="cpu", weights_only=True)["seed"]
        results["seeds"][str(seed)] = {
            "ordinary": score(model, graphs),
            "wide": score(model, wider),
        }
    baseline = Reasoner()
    model = GR3(reader=baseline.reader)
    results["reader_parameters"] = sum(x.numel() for x in model.reader.parameters())
    results["policy_parameters"] = sum(x.numel() for x in model.net.parameters())
    results["reader_sha256"] = hashlib.sha256(
        (ROOT.parent / "gr2" / "gr2.pt").read_bytes()
    ).hexdigest()
    results["policy_sha256"] = hashlib.sha256(
        (ROOT / "policy.pt").read_bytes()
    ).hexdigest()
    for label, m in [("GR-2", baseline), ("GR-3", model)]:
        results[label] = {
            "handwritten": handwritten(m),
            "paths": english(m, random.Random(810), label == "GR-3"),
        }
    trace = model.ask(EXAMPLE, QUESTION)
    (ROOT / "example.json").write_text(json.dumps(trace, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    (ROOT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
