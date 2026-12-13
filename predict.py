"""Command line inference for one graph of named, single-input Boolean rules."""

import argparse
import json
import re
from pathlib import Path

import torch

from gr1 import CAPACITY, LABELS, PHRASES, load


def parse(text, query, depth):
    if not 1 <= depth <= 64:
        raise ValueError("Choose 1 to 64 links before the terminal.")
    rows = []
    sources = set()
    for line in text.splitlines():
        words = line.strip().rstrip(".").lower().split()
        if not words:
            continue
        name = words[0]
        if name in sources:
            raise ValueError(f"Duplicate definition for {name}.")
        sources.add(name)
        phrase = " ".join(words[1:])
        if phrase in PHRASES[6:]:
            target = name
        else:
            phrase = " ".join(words[1:-1])
            target = words[-1]
            if phrase not in PHRASES[:6]:
                raise ValueError(f"Unrecognized rule for {name}.")
        rows.append((name, target, PHRASES.index(phrase)))
    if len(rows) > CAPACITY:
        raise ValueError(f"Maximum of {CAPACITY} nodes.")
    if not all(re.fullmatch("[a-z][a-z0-9_]{0,20}", s) for s in sources):
        raise ValueError("Use simple names such as Mira or node_12.")
    ids = {s: i for i, s in enumerate(sorted(sources))}
    query = query.lower().strip()
    if query not in ids or any(t not in ids for _, t, _ in rows):
        raise ValueError("Every referenced name needs one definition.")
    # Validate depths for every node, independent of the query. No truth evaluation.
    levels = {s: 0 for s, _, r in rows if r >= 6}
    for _ in range(depth):
        levels.update({s: levels[t] + 1 for s, t, r in rows if r < 6 and t in levels})
    if levels.get(query) != depth:
        raise ValueError(
            "Depth must match the query's number of links to its terminal."
        )
    edges = torch.tensor([[[ids[s], ids[t], r] for s, t, r in rows]])
    return (*edges.unbind(2), torch.tensor([ids[query]]), depth + 1), rows


@torch.inference_mode()
def predict(net, text, query, depth, ops=None):
    x, rows = parse(text, query, depth)
    logits, states, attention = net(*x, ops=ops)
    trace = []
    for a, h in zip(attention[0], states[0]):
        s, d, r = rows[a.argmax().item()]
        trace.append(
            {
                "node": s,
                "rule": PHRASES[r],
                "target": d if r < 6 else None,
                "attention": a.max().item(),
                "state": h.tolist(),
            }
        )
    return {
        "answer": LABELS[logits[0].argmax().item()],
        "probabilities": dict(zip(LABELS, logits[0].softmax(-1).tolist())),
        "trace": trace,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="geo/model.pt")
    p.add_argument("--graph", type=Path, default=Path("example.txt"))
    p.add_argument("--query", default="Mira")
    p.add_argument("--depth", type=int, default=3)
    a = p.parse_args()
    torch.set_num_threads(2)
    print(
        json.dumps(
            predict(load(a.checkpoint), a.graph.read_text(), a.query, a.depth), indent=2
        )
    )
