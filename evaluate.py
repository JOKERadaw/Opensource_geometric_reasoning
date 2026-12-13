"""Measure both members of each unseen pair independently, holding the weights fixed."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gr1 import PHRASES, load
from tasks import batch


@torch.inference_mode()
def evaluate(path, n=500, seed=72019):
    model = load(path)
    ops = model.operators()
    result = {
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "seed": seed,
        "triples_per_setting": n,
        "results": [],
        "operators": dict(zip(PHRASES, ops.tolist())),
    }
    for depth, width in [(1, 4), (2, 4), (4, 4), (8, 4), (16, 4), (8, 10), (24, 5)]:
        rng = np.random.default_rng([seed, depth, width])
        scores = []
        confusion = torch.zeros(3, 3, dtype=torch.long)
        for i in range(0, n, 25):
            x, y = batch(rng, min(25, n - i), depth, width, heldout=True)
            out, _states, _ = model(*x, ops=ops)
            a, b, c = (out.argmax(-1) == y[:, -1]).view(-1, 3).T
            # Swap latent states across independent problems halfway through.
            # Only score originals. No labels participate in the intervention.
            orig = tuple(t[::3] if torch.is_tensor(t) else t for t in x)
            shuffled = model(*orig, ops=ops, intervene=depth // 2)[0].argmax(-1)
            truth = y[::3, -1]
            confusion += torch.bincount(
                3 * truth + out[::3].argmax(-1), minlength=9
            ).reshape(3, 3)
            scores.append(
                torch.stack([a, a & b, a & c, a & b & c, shuffled == truth], 1)
            )
        totals = torch.cat(scores).sum(0).tolist()
        row = {
            "depth": depth,
            "width": width,
            **dict(
                zip(
                    (
                        "original",
                        "strict_flip",
                        "strict_hold",
                        "all_three",
                        "state_swap",
                    ),
                    totals,
                )
            ),
            "confusion": confusion.tolist(),
        }
        print(row, flush=True)
        result["results"].append(row)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=72019)
    a = p.parse_args()
    torch.set_num_threads(2)
    result = evaluate(a.checkpoint, a.n, a.seed)
    a.checkpoint.with_name("evaluation.json").write_text(json.dumps(result, indent=2))
