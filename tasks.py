"""Independent simulator and paired generator. Every query has exactly one path."""

import numpy as np
import torch

from gr1 import CAPACITY


def simulate(edges, start, depth):
    lookup = {int(s): (int(d), int(r)) for s, d, r in edges}
    state = 0
    node = int(start)
    labels = []
    for _ in range(depth + 1):
        node, op = lookup[node]
        if op < 6:
            state ^= op % 2
        else:
            terminal = (op - 6) % 3
            state = 2 if terminal == 2 else state ^ terminal
        labels.append(state)
    return labels


def examples(rng, n, depth, width=4, heldout=False):
    """Emit triples in original, relevant swap, unrelated swap order."""
    assert width >= 3 and depth >= 1
    offset, count = (256, CAPACITY - 256) if heldout else (0, 256)
    if (depth + 1) * width > count:
        raise ValueError("Too many nodes for this split")
    records, queries, traces = [], [], []
    while len(records) < n * 3:
        # Randomize every layer's names. No information about row is in a name.
        names = rng.choice(count, (depth + 1, width), replace=False) + offset
        rows = np.empty((depth + 1, width, 3), dtype=np.int64)
        rows[:, :, 0] = names
        rows[:-1, :, 1] = names[1:]
        rows[-1, :, 1] = names[-1]
        rows[:-1, :, 2] = rng.integers(6, size=(depth, width))
        rows[-1, :, 2] = rng.integers(6, 12, width)
        q = names[0, 0]
        layer = rng.integers(depth)
        changed, stable = rows.copy(), rows.copy()
        changed[layer, :2, 1] = rows[layer, [1, 0], 1]
        stable[layer, 1:3, 1] = rows[layer, [2, 1], 1]
        order = rng.permutation(rows.shape[0] * width)
        trio = [x.reshape(-1, 3)[order] for x in (rows, changed, stable)]
        labels = [simulate(x, q, depth) for x in trio]
        if labels[0][-1] == labels[1][-1]:
            continue
        assert labels[0] == labels[2]
        records.extend(trio)
        queries.extend([q] * 3)
        traces.extend(labels)
    return np.stack(records), np.array(queries), np.array(traces)


def batch(rng, n, depth, width=4, heldout=False, device="cpu"):
    rows, q, trace = examples(rng, n, depth, width, heldout)
    s, d, r = torch.as_tensor(rows, device=device).unbind(-1)
    return (s, d, r, torch.as_tensor(q, device=device), depth + 1), torch.as_tensor(
        trace, device=device
    )
