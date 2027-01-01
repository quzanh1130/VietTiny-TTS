"""One way of reading for every voice: phonemes + word joints + accent + reader -> length, pitch and loudness of every phoneme.

`Style` is trained on all voices together (data/vi/shared_style.py), each measured against its own average. `SharedRhythm` packs
it for export with the interface of rhythm.py (phonemes, voice_vec -> hint, log_dur). It finds the reader by looking the first
part of the voice vector up in a table, so only known voices can be used: a mixed vector reads like its nearest neighbour.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rhythm import Follow, RhythmBlock

SPACE = 16  # id of the space in datasets/vi/vocab.json


class Style(nn.Module):
    def __init__(self, dim: int = 192, layers: int = 5, heads: int = 4, drop: float = 0.1, readers: int = 66, vocab: int = 179) -> None:
        super().__init__()
        self.cfg = {"dim": dim, "layers": layers, "heads": heads, "drop": drop, "readers": readers}
        self.emb = nn.Embedding(vocab, dim)
        self.j1, self.j2 = nn.Embedding(4, dim), nn.Embedding(4, dim)  # the joint that closes the syllable, the one that opened it
        self.acc, self.reader = nn.Embedding(4, dim), nn.Embedding(readers + 1, dim)  # last reader row: nobody in particular
        nn.init.zeros_(self.reader.weight)
        self.film = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.blocks = nn.ModuleList(RhythmBlock(dim, heads, drop) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 5))
        h = dim // heads // 2
        self.register_buffer("freq", 10000.0 ** (-torch.arange(h) / h), persistent=False)

    def read(self, ids: torch.Tensor, joints: torch.Tensor, c: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """ids [B, P], joints [B, P, 2], c [B, dim] accent + reader -> [B, P, 5]: log length, pitch at start, middle and end, loudness."""
        x = self.emb(ids) + self.j1(joints[..., 0]) + self.j2(joints[..., 1]) + c[:, None]
        a = torch.arange(ids.shape[1], device=ids.device)[:, None] * self.freq
        bias = torch.zeros(1, 1, 1, 1, device=ids.device) if mask is None else (1 - mask[:, None, None]) * -1e4
        for b in self.blocks:
            x = b(x if mask is None else x * mask[..., None], a.cos(), a.sin(), bias)
        k, m = self.film(c)[:, None].chunk(2, -1)
        return self.out(self.norm(x) * (1 + k) + m)

    def forward(self, ids: torch.Tensor, joints: torch.Tensor, accent: torch.Tensor, reader: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.read(ids, joints, self.acc(accent) + self.reader(reader), mask)


class SharedRhythm(nn.Module):
    """n rows: every voice, and every voice as it reads English. keys [n, enc_dim] are the first parts of the voice vectors."""

    def __init__(self, style: dict, n: int, enc_dim: int, punct: list[int], marks: list[int]) -> None:
        super().__init__()
        self.net, self.follow = Style(**style), Follow(enc_dim)
        for name, shape in {"keys": (n, enc_dim), "cond": (n, style["dim"]), "mean": (n,), "loud": (n, 2), "gain": (n, 1), "floor": (n,)}.items():
            self.register_buffer(name, torch.zeros(shape))
        self.register_buffer("punct", torch.tensor(punct))
        self.register_buffer("silent", torch.tensor([0, SPACE, *punct, *marks]))  # no sound of their own: the floor is not for them

    def joints(self, ids: torch.Tensor) -> torch.Tensor:
        """What the phonemes alone tell: 3 at punctuation and edges, 0 unknown. In training, compounds are known too."""
        n = ids.shape[1]
        i = torch.arange(n, device=ids.device)
        sp = ids[0] == SPACE
        p = (ids[0][:, None] == self.punct[None]).any(1)
        before = torch.cat([p[:1], p[:-1]])  # is the phoneme before this one a punctuation mark
        nxt = torch.where(sp[None] & (i[None] >= i[:, None]), i[None], n).min(1).values
        prv = torch.where(sp[None] & (i[None] < i[:, None]), i[None], -1).max(1).values
        look = torch.cat([before, torch.ones_like(before[:1])])  # past the end counts as an edge
        return torch.stack([look[nxt], look[torch.where(prv < 0, n, prv)]], 1).to(torch.int64)[None] * 3

    def forward(self, ids: torch.Tensor, voice_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k = ((voice_vec[:, : self.keys.shape[1]] - self.keys) ** 2).sum(1).argmin(0, keepdim=True)
        y = self.net.read(ids, self.joints(ids), self.cond[k])
        ls = self.loud[k][:, None]
        pr = torch.cat([y[..., 1:4] * self.gain[k][:, None], y[..., 4:] * ls[..., 1:] + ls[..., :1]], -1)
        f = self.follow
        sound = (ids[..., None] != self.silent).all(-1)
        length = torch.maximum(y[..., 0] + self.mean[k][:, None], self.floor[k][:, None] * sound)  # log frames
        return f.down(F.gelu(f.up(pr.transpose(1, 2))).transpose(1, 2)), length
