"""Generate supervised traces from small random graphs and fit a shared action policy."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from policy import (
    KNOWN,
    NEEDED,
    REQUEST,
    ROOT,
    WRITE,
    Graph,
    Policy,
    initial,
    observe,
    route,
)


def generate(batch=48, rows=18, count=14, depth=4):
    # Signed literals are opaque addresses. Include cycles, disconnected
    # branches, alternate proofs, conjunctions and wrong-subject distractors.
    head = torch.randint(count, (batch, rows))
    kind = torch.randint(5, (batch, rows)).clamp(max=2)
    body = torch.randint(count, (batch, rows, 2))
    body[:, :, 1].masked_fill_(torch.rand(batch, rows) < 0.56, -1)
    body[kind != 2] = -1
    # Plant paths with missing, irrelevant or matching root evidence.
    head[:, 0] = torch.randint(2, (batch,))
    for j in range(depth):
        if j:
            head[:, j] = j + 1
        kind[:, j] = 2
        body[:, j, 0] = j + 2
    head[:, depth] = depth + 1
    return Graph(head, body, kind, count)


def teach(obs):
    """Training labels only. The runtime has no access to this teacher."""
    head, args, kind, query = obs
    active = (head[:, :, NEEDED] > 0) & (head[:, :, KNOWN] == 0) & (kind != 0)
    missing = (args[:, :, :, 2] > 0) & (args[:, :, :, NEEDED] == 0)
    blocked = (args[:, :, :, 2] > 0) & (args[:, :, :, KNOWN] == 0)
    ask = active & missing.any(-1)
    give = active & ~blocked.any(-1)
    act = REQUEST * ask.long() + WRITE * give.long()
    stop = ~active.logical_and(missing.any(-1) | ~blocked.any(-1)).any(-1)
    label = query[:, 0] + 2 * query[:, 1]
    return act, stop.long(), label.long()


def traces(g):
    mem = initial(g)
    live = torch.ones(len(g.head), dtype=torch.bool)
    examples = []
    for _ in range(2 * g.count + 1):
        inputs = observe(g, mem)
        action, stop, y = teach(inputs)
        examples.append(tuple(t[live] for t in (*inputs, action, stop, y)))
        live = live & ~stop.bool()
        if not live.any():
            break
        mem = route(g, mem, action)
    assert not live.any()
    return tuple(torch.cat(t) for t in zip(*examples))


def fit(seed, steps, path):
    torch.manual_seed(seed)
    net = Policy()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    total = 0
    for i in range(1, steps + 1):
        x1, x2, x3, q, act, stop, label = traces(generate(depth=1 + (i % 4)))
        total += len(q)
        a, s, y = net(x1, x2, x3, q)
        loss = (
            F.cross_entropy(
                a.transpose(1, 2), act, weight=torch.tensor([1.0, 6.0, 6.0])
            )
            + F.cross_entropy(s, stop)
            + F.cross_entropy(y, label)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        if i % 100 == 0 or i == steps:
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "step": i,
                        "graphs": 48 * i,
                        "states": total,
                        "loss": round(loss.item(), 6),
                        "action_errors": int((a.argmax(-1) != act).sum()),
                        "stop_errors": int((s.argmax(-1) != stop).sum()),
                        "read_errors": int((y.argmax(-1) != label).sum()),
                    }
                ),
                flush=True,
            )
    torch.save(
        {
            "state": net.state_dict(),
            "seed": seed,
            "steps": steps,
            "graphs": 48 * steps,
            "states": total,
        },
        path,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--out", type=Path, default=ROOT / "policy.pt")
    args = p.parse_args()
    torch.set_num_threads(1)
    fit(args.seed, args.steps, args.out)
