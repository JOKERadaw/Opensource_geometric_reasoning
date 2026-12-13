"""Synthetic semantic-role training. Blank content words use the same token ID."""

import argparse
import json
import random
import time

import torch
import torch.nn.functional as F

from model import ROOT, Geometry, Reader, encode


# n is a named individual. p/q and h are antecedent and consequent respectively.
# The annotation convention uses capital letters for explicitly negated predicates.
def sentence(r):
    choice = r.choice

    def part(letter, plural=False, base=False):
        neg = r.random() < 0.30
        is_ = "are" if plural else "is"
        do = "do" if plural or base else "does"
        has = "have" if plural or base else "has"
        key = letter.upper() if neg else letter
        if neg:
            return choice(
                [
                    f"{is_} not {key}",
                    f"{is_} not a {key}",
                    f"can not {key}",
                    f"{do} not {key}",
                    f"{do} not have {key}",
                    f"{is_} never {key}",
                ]
            )
        return choice(
            [
                f"{is_} {key}",
                f"{is_} a {key}",
                f"{is_} an {key}",
                f"can {key}",
                f"{has} {key}",
                key,
                f"{is_} always {key}",
            ]
        )

    a = choice(["n", "the n"])
    kind = r.randrange(10)
    if kind < 3:
        s = choice(
            [
                f"{a} {part('h')}",
                f"{a} is h and h",
                f"{a} is h and not H",
                f"{a} is both h and h",
                f"{a} {part('h')}",
                f"{a} {part('h')} and {part('h')}",
                f"{a} {part('h')}",
            ]
        )
    elif kind == 3:
        s = (
            choice(["is", "was", "can", "does", "did", "will"])
            + " "
            + a
            + " "
            + choice(["h", "a h", "an h", "not H", "not a H", "have h", "not have H"])
        )
    elif kind == 4:
        s = (
            choice(["is it true that", "we know that", "in fact", "given that", ""])
            + " "
            + a
            + " "
            + part("h")
        )
    elif kind < 7:
        det = choice(["all", "every", "any", "each", "", "all", "every single"])
        s = choice(
            [
                f"{det} p {part('h', det in ('', 'all'))}",
                f"{det} p {part('h', True)}",
                f"{det} p {part('h')}",
                f"{det} p {part('h', True)}",
                f"{det} p {part('h')}",
                f"{det} p are h and h",
                f"{det} p is h and h",
                "no p is a H",
                "no p are H",
                "no p can H",
                "no p is H",
                "no p are a H",
                "p are h",
                "p can h",
                "p h",
                "p have h",
                "p are not H",
                "p do not H",
                "being p means being h",
                "being a p means being a h",
            ]
        )
    else:
        subj = choice(
            [
                "something",
                "it",
                "someone",
                "anyone",
                "a thing",
                "a person",
                "somebody",
                "an object",
                "they",
            ]
        )
        body = choice(
            [
                part("p"),
                part("p"),
                f"{part('p')} and {part('q')}",
                "is p and q",
                "is both p and q",
                "is a p",
                "is p",
                "is p and not Q",
                "is a p and q",
            ]
        )
        head = part("h")
        if kind == 7:
            s = (
                choice(
                    [
                        "anyone who",
                        "everyone who",
                        "anything that",
                        "everything that",
                        "every person who",
                        "each thing that",
                        "all things that",
                        "people who",
                        "things that",
                    ]
                )
                + " "
                + body
                + " "
                + head
            )
        elif kind == 8:
            s = (
                choice(["every", "each", "any", "all", "a", "an", ""])
                + " p "
                + choice(["who", "that", "which"])
                + " "
                + part("q")
                + " "
                + head
            )
        else:
            s = (
                choice(["if", "whenever", "when"])
                + " "
                + subj
                + " "
                + body
                + " "
                + choice(["then ", ""])
                + choice(["it", "they"])
                + " "
                + head
            )
    words = s.split()
    tags = [
        {"n": 1, "p": 4, "q": 4, "P": 5, "Q": 5, "h": 2, "H": 3}.get(w, 0)
        for w in words
    ]
    return ["x" if t else w for w, t in zip(words, tags)], tags


def geo_targets():
    i = torch.arange(4)
    op, a, b = torch.meshgrid(i, i, i, indexing="ij")
    answers = torch.stack(
        [a | b, (a & b & 1) | ((a | b) & 2), ((a & 1) << 1) | ((a & 2) >> 1), a & 1]
    )
    return a, b, op, answers.gather(0, op.unsqueeze(0))[0]


def train(seed, steps, batch, path):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = random.Random(seed)
    net = Reader()
    geo = Geometry()
    print(
        json.dumps(
            {"parameters": sum(p.numel() for m in (net, geo) for p in m.parameters())}
        ),
        flush=True,
    )
    go = torch.optim.AdamW(geo.parameters(), lr=0.002)
    a, b, o, y = geo_targets()
    for _ in range(120):
        loss = F.cross_entropy(geo(a, b, o).flatten(0, 2), y.flatten())
        go.zero_grad()
        loss.backward()
        go.step()
    assert geo.table() == y.tolist()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00022, weight_decay=0.01, fused=True)
    start = time.monotonic()
    weights = torch.tensor([0.15, 1.0, 1.0, 1.0, 1.0, 1.0])
    for step in range(1, steps + 1):
        words, tags = zip(*(sentence(rng) for _ in range(batch)))
        tokens = encode(words)
        labels = torch.tensor([t + [-100] * (tokens.shape[1] - len(t)) for t in tags])
        logits = net(tokens)
        loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), weight=weights)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        if step == int(0.7 * steps):
            opt.param_groups[0]["lr"] *= 0.25
        opt.step()
        if step % 20 == 0 or step == steps:
            exact = (
                ((logits.argmax(-1) == labels) | (labels == -100))
                .all(-1)
                .float()
                .mean()
            )
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": round(loss.item(), 5),
                        "exact": round(exact.item(), 4),
                        "seconds": round(time.monotonic() - start, 1),
                    }
                ),
                flush=True,
            )
        if step % 100 == 0 or step == steps:
            torch.save(
                {
                    "reader": net.state_dict(),
                    "geometry": geo.state_dict(),
                    "seed": seed,
                    "steps": step,
                    "batch": batch,
                },
                path.with_suffix(".tmp"),
            )
            path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--out", type=type(ROOT), default=ROOT / "gr2.pt")
    args = p.parse_args()
    train(args.seed, args.steps, args.batch, args.out)
