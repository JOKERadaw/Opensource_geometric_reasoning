import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gr1 import GR1
from tasks import batch


def losses(logits, states, y, aux):
    ce = F.cross_entropy(logits, y[:, -1])
    if not aux:
        return ce
    # Stage-wise supervision of composed state, plus paired consistency.
    alignment = (states - F.one_hot(y, 3)).square().sum(-1).mean()
    orig, alt, hold = states[:, -1].reshape(-1, 3, 3).unbind(1)
    invariant = (orig - hold).square().sum(-1).mean()
    separate = F.relu(1 - (orig - alt).abs().sum(-1)).mean()
    return ce + 2 * alignment + 0.25 * (invariant + separate)


def train(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = GR1().to(a.device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("parameters", params, flush=True)
    assert params == 25_000_000
    base = [
        p
        for name, p in model.named_parameters()
        if not name.startswith(("readout", "sharpness", "address"))
    ]
    opt = torch.optim.AdamW(
        [
            {"params": base, "lr": a.lr},
            {"params": model.readout.parameters(), "lr": 0.004},
            {
                "params": [model.sharpness, model.address.weight],
                "lr": 0.02,
                "weight_decay": 0,
            },
        ],
        weight_decay=0.01,
        fused=True,
    )
    start = 0
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    if a.resume:
        saved = torch.load(a.resume, weights_only=True, map_location=a.device)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        start = saved["step"]
    elif (out / "model.pt").exists():
        raise FileExistsError("Choose a fresh --out folder or use --resume")
    stamp = time.monotonic()
    for i in range(start + 1, a.steps + 1):
        depth = 1 if i <= 30 else int(rng.integers(1, min(4, 1 + i // 30) + 1))
        x, y = batch(rng, a.triples, depth, device=a.device)
        opt.zero_grad(set_to_none=True)
        logits, states, _ = model(*x)
        loss = losses(logits, states, y, not a.plain)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        if i % 10 == 0 or i == 1 or i == a.steps:
            row = {
                "step": i,
                "depth": depth,
                "loss": round(loss.item(), 5),
                "accuracy": round(
                    (logits.argmax(-1) == y[:, -1]).float().mean().item(), 4
                ),
                "grad_norm": round(norm.item(), 4),
                "seconds": round(time.monotonic() - stamp, 2),
            }
            print(row, flush=True)
            with (out / "training.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
        if i % 100 == 0 or i == a.steps:
            data = {
                "model": model.state_dict(),
                "step": i,
                "params": params,
                "config": vars(a),
            }
            for file in ("model.pt", "resume.pt"):
                if file == "resume.pt":
                    data.update(optimizer=opt.state_dict(), rng=rng.bit_generator.state)
                torch.save(data, out / "temp.pt")
                (out / "temp.pt").replace(out / file)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--triples", type=int, default=24)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.00012)
    p.add_argument("--out", default="run")
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume")
    p.add_argument("--plain", action="store_true", help="answer cross-entropy alone")
    train(p.parse_args())
