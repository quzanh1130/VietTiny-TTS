"""Reads the whole text once and decides its rhythm: phoneme lengths, plus a hint for the acoustic decoder.

The streaming encoder of Chotu-TTS sees a sliding window; this one sees everything, so that lengths and pauses can follow
words, clauses and the sentences around them.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RhythmBlock(nn.Module):
    def __init__(self, dim: int, heads: int, drop: float) -> None:
        super().__init__()
        self.heads, self.drop = heads, drop
        self.conv = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.up, self.down = nn.Linear(dim, 3 * dim), nn.Linear(3 * dim, dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        b, t, d = x.shape
        x = x + self.conv(x.transpose(1, 2)).transpose(1, 2)
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)

        def rot(a: torch.Tensor) -> torch.Tensor:
            u, w = a.chunk(2, -1)
            return torch.cat([u * cos - w * sin, u * sin + w * cos], -1)

        s = rot(q) @ rot(k).transpose(-2, -1) * (d // self.heads) ** -0.5
        if bias is not None:
            s = s + bias
        a = torch.softmax(s, -1) @ v
        x = x + F.dropout(self.out(a.transpose(1, 2).reshape(b, t, d)), self.drop, self.training)
        return x + F.dropout(self.down(F.gelu(self.up(self.norm2(x)))), self.drop, self.training)


class Rhythm(nn.Module):
    def __init__(self, vocab: int, spk_dim: int, out_dim: int, dim: int = 160, layers: int = 4, heads: int = 4, drop: float = 0.1) -> None:
        super().__init__()
        self.emb, self.spk = nn.Embedding(vocab, dim), nn.Linear(spk_dim, dim)
        self.blocks = nn.ModuleList(RhythmBlock(dim, heads, drop) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.hint = nn.Linear(dim, out_dim)
        nn.init.zeros_(self.hint.weight)
        nn.init.zeros_(self.hint.bias)
        h = dim // heads // 2
        self.register_buffer("freq", 10000.0 ** (-torch.arange(h) / h), persistent=False)

    def forward(self, ids: torch.Tensor, spk: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """ids [B, P], spk [B, spk_dim], mask [B, P] of 0/1 -> hint [B, P, out_dim], log lengths [B, P]."""
        x = self.emb(ids) + self.spk(spk)[:, None]
        a = torch.arange(ids.shape[1], device=ids.device)[:, None] * self.freq
        cos, sin = a.cos(), a.sin()
        bias = None if mask is None else (1 - mask[:, None, None]) * -1e4
        for b in self.blocks:
            if mask is not None:
                x = x * mask[..., None]
            x = b(x, cos, sin, bias)
        x = self.norm(x)
        return self.hint(x), self.head(x)[..., 0]


class Follow(nn.Module):
    """No opinion of its own: hands the wanted pitch (start, middle, end) and loudness of every phoneme to the decoder.

    Trained with the recording's own values (dataset.phoneme_prosody), used with those of reading_style.Style.
    """

    def __init__(self, out_dim: int, dim: int = 128, n: int = 4) -> None:
        super().__init__()
        self.up, self.down = nn.Conv1d(n, dim, 3, padding=1), nn.Linear(dim, out_dim)

    def forward(self, ids: torch.Tensor, given: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.down(F.gelu(self.up(given.to(self.down.weight.dtype).transpose(1, 2))).transpose(1, 2))
        return h, torch.zeros(ids.shape, device=ids.device)
