"""GR-1: a structured, recurrent neural reasoner over unary rules."""

import torch
import torch.nn.functional as F
from torch import nn

LABELS = ("True", "False", "Unknown")
# Each phrase is tokenized. Only the simulator knows its logical effect.
RULES = (
    "copies",
    "inverts",
    "agrees with",
    "disagrees with",
    "has the same value as",
    "has the opposite value to",
)
ENDS = ("is true", "is false", "is unknown", "is on", "is off", "is unspecified")
PHRASES = RULES + ENDS
WORDS = {w: i + 4 for i, w in enumerate(sorted(set(" ".join(PHRASES).split())))}
CAPACITY = 384


def tokens(phrase):
    row = [1, 2, 3] + [WORDS[w] for w in phrase.split()]
    return row + [0] * (8 - len(row))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(512)
        self.qkv = nn.Linear(512, 1536)
        self.out = nn.Linear(512, 512)
        self.ff = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 1992), nn.GELU(), nn.Linear(1992, 512)
        )

    def forward(self, x, mask):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, 8, 64).permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(z.transpose(1, 2).reshape(b, t, 512))
        return x + self.ff(x)


class GR1(nn.Module):
    def __init__(self):
        super().__init__()
        self.word = nn.Embedding(64, 512, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(8, 512) * 0.12)
        self.blocks = nn.ModuleList(Block() for _ in range(8))
        self.map_rows = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 3))
        self.address = nn.Embedding(CAPACITY, 512)
        self.sharpness = nn.Parameter(torch.tensor(6.0))
        self.log_scale = nn.Parameter(torch.tensor(0.0))
        self.readout = nn.Sequential(nn.Linear(3, 584), nn.GELU(), nn.Linear(584, 3))
        self.register_buffer("phrases", torch.tensor([tokens(s) for s in PHRASES]))
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.018)
                nn.init.zeros_(layer.bias)

    def operators(self):
        # The three state tokens produce the rows of a learned stochastic matrix.
        x = self.word(self.phrases) + self.pos
        mask = self.phrases[:, None, None, :] != 0
        for layer in self.blocks:
            x = layer(x, mask)
        return (self.map_rows(x[:, :3]) * self.log_scale.exp()).softmax(-1)

    def forward(self, src, dst, rel, query, steps, ops=None, intervene=None):
        """Inputs are shuffled edge lists. No path, answer or pair ID is supplied."""
        if ops is None:
            ops = self.operators()
        keys = F.normalize(self.address(src), dim=-1)
        vals = F.normalize(self.address(dst), dim=-1)
        pointer = F.normalize(self.address(query), dim=-1)
        # Shared addressing prior: prefer identical names at successive hops.
        maps = ops[rel].flatten(-2)
        state = pointer.new_zeros(len(src), 3)
        state[:, 0] = 1.0
        states, attentions = [], []
        for t in range(steps):
            weights = ((keys * pointer[:, None, :]).sum(-1) * self.sharpness).softmax(
                -1
            )
            pointer = F.normalize((weights[..., None] * vals).sum(1), dim=-1)
            operator = (weights[..., None] * maps).sum(1).view(-1, 3, 3)
            state = (state[:, :, None] * operator).sum(1)
            if intervene is not None and t == intervene:
                state = state.roll(1, dims=0)
            states.append(state)
            attentions.append(weights)
        return self.readout(state), torch.stack(states, 1), torch.stack(attentions, 1)


def load(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    net = GR1()
    net.load_state_dict(payload["model"])
    return net.eval()
