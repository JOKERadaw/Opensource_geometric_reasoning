"""GR-2. Learn semantic roles, then compose evidence in a 256-D prototype space."""

import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

# Content identity is copied from the passage, never assigned a learned truth value.
WORDS = """a an the is are was were be has have had do does did can cannot will would
must not never no all every each any if then when whenever who that which both and
also always usually still indeed really very in fact it they someone somebody
something anyone anybody anything everyone everybody everything people things
person thing of true false whether given we know assuming as well these those
anyone every single being means implies with for holds such only some either or
unless but neither nor nothing nobody none may might sometimes often many most
without certainly actually definitely""".split()
VOCAB = {w: i + 2 for i, w in enumerate(sorted(set(WORDS)))}
MAX = 32
TAGS = ("skip", "entity", "head", "neg_head", "body", "neg_body")
STATES = ("Unknown", "True", "False", "Conflict")
OPS = ("union", "and", "negate", "support")
ROOT = Path(__file__).parent


def split(s):
    s = (
        s.lower()
        .replace("’", "'")
        .replace("can't", "can not")
        .replace("cannot", "can not")
    )
    s = re.sub(r"n['‘]t\b", " not", s)
    s = re.sub(r"\b([a-z]+)'s\b", r"\1 is", s)
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", s)


def encode(batch):
    size = max(map(len, batch))
    if size > MAX:
        raise ValueError(f"Please keep each sentence under {MAX + 1} words.")
    return torch.tensor(
        [
            [VOCAB.get(w, 1) for w in words] + [0] * (size - len(words))
            for words in batch
        ]
    )


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(512)
        self.qkv = nn.Linear(512, 1536)
        self.out = nn.Linear(512, 512)
        self.ff = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 1984), nn.GELU(), nn.Linear(1984, 512)
        )

    def forward(self, x, mask):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, 8, 64).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, 512))
        return x + self.ff(x)


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.word = nn.Embedding(len(VOCAB) + 2, 512, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(MAX, 512) * 0.55)
        self.blocks = nn.ModuleList(Block() for _ in range(8))
        self.tags = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, len(TAGS)))
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.015)
                nn.init.zeros_(layer.bias)

    def forward(self, ids):
        x = self.word(ids) + self.pos[: ids.shape[1]]
        mask = ids[:, None, None, :] != 0
        for layer in self.blocks:
            x = layer(x, mask)
        return self.tags(x)


class Geometry(nn.Module):
    def __init__(self):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(4, 256))
        self.op = nn.Embedding(4, 256)
        self.update = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Linear(256, 256))

    def forward(self, a, b, op):
        x = torch.cat([self.prototypes[a], self.prototypes[b], self.op(op)], dim=-1)
        z = F.normalize(self.update(x), dim=-1)
        return 16 * z @ F.normalize(self.prototypes, dim=-1).T

    def table(self):
        # Both inputs and operations have four values. Cache all 64 neural outputs.
        i = torch.arange(4)
        o, a, b = torch.meshgrid(i, i, i, indexing="ij")
        return self(a, b, o).argmax(-1).tolist()


def load(path=ROOT / "gr2.pt"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    reader, geo = Reader(), Geometry()
    reader.load_state_dict(data["reader"])
    geo.load_state_dict(data["geometry"])
    return reader.eval(), geo.eval()
