"""Recurrent query-driven policy. Inputs are parsed rules, with no oracle scores."""

from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
IGNORE, REQUEST, WRITE = range(3)
NEEDED, KNOWN = range(2)


class Graph(NamedTuple):
    head: torch.Tensor  # [batch,rows] signed atom ids
    body: torch.Tensor  # [batch,rows,arity] -1 for absent premises
    kind: torch.Tensor  # [batch,rows] 0 other subject, 1 queried subject, 2 universal
    count: int


def initial(g):
    memory = torch.zeros(len(g.head), g.count, 2)
    # The query and its opposite always occupy addresses 0 and 1.
    memory[:, :2, NEEDED] = 1
    return memory


def observe(g, memory):
    b = torch.arange(len(g.head))
    head = memory[b[:, None], g.head]
    args = memory[b[:, None, None], g.body.clamp_min(0)]
    present = g.body.ge(0).unsqueeze(-1)
    return head, torch.cat([args * present, present], -1), g.kind, memory[:, :2, KNOWN]


def route(g, mem, actions):
    """Apply decisions in parallel with no rule validity checks or closure test."""
    out = mem.clone()
    dst = g.body.flatten(1)
    requests = (actions.eq(REQUEST).unsqueeze(-1) & g.body.ge(0)).flatten(1)
    out[:, :, NEEDED].scatter_reduce_(1, dst.clamp_min(0), requests.float(), "amax")
    out[:, :, KNOWN].scatter_reduce_(1, g.head, actions.eq(WRITE).float(), "amax")
    return out


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.arg = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 32))
        self.kind = nn.Embedding(3, 16)
        self.row = nn.Sequential(
            nn.Linear(50, 96), nn.GELU(), nn.Linear(96, 64), nn.GELU()
        )
        self.action = nn.Linear(64, 3)
        self.pool = nn.Linear(64, 32)
        self.halt = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 2))
        self.answer = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 4))

    def forward(self, head, args, kind, query):
        messages = self.arg(args).amax(dim=2)
        h = self.row(torch.cat([head, messages, self.kind(kind)], -1))
        return self.action(h), self.halt(self.pool(h).amax(dim=1)), self.answer(query)


def load_policy(path=ROOT / "policy.pt"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    net = Policy()
    net.load_state_dict(data["state"])
    return net.eval()
