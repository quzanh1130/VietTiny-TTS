"""VietTiny neural vocoder: same inputs as ChotuV03Vocoder, but the network draws the spectrum itself.

A pitch-pulse train and white noise are only hints: at every frame (160 Hz) the network outputs a complex
filter for the pulses, a gain for the noise, and a free complex spectrum added on top (as in Vocos), so it
is not limited to "pulses + noise through a filter". Inverse STFT with overlap-add gives 24 kHz audio.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .v03.vocoder import FS, HOP_80HZ, N_BAP, N_LATENT, N_MCEP, ChannelNorm1d, make_mel_basis

HOP = HOP_80HZ // 2
N_FFT = 6 * HOP
N_BINS = N_FFT // 2 + 1


class Block(nn.Module):
    """ConvNeXt block with speaker FiLM; `ahead` frames of look-ahead."""

    def __init__(self, dim: int, mid: int, ahead: int, kernel: int = 7) -> None:
        super().__init__()
        self.pad = (kernel - 1 - ahead, ahead)
        self.dw = nn.Conv1d(dim, dim, kernel, groups=dim)
        self.norm = ChannelNorm1d(dim)
        self.up = nn.Linear(dim, mid)
        self.down = nn.Linear(mid, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw(F.pad(x, self.pad))) * (1 + scale) + shift
        h = self.down(F.gelu(self.up(h.transpose(1, 2)))) * self.gamma
        return x + h.transpose(1, 2)


class NeuralVocoder(nn.Module):
    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__()
        c = cfg or {}
        dim, mid = int(c.get("dim", 256)), int(c.get("mid_dim", 768))
        n, spk = int(c.get("n_blocks", 8)), int(c.get("spk_dim", 128))
        self.n, self.dim = n, dim
        self._cfg = {"type": "neural", "dim": dim, "mid_dim": mid, "n_blocks": n, "spk_dim": spk,
                     "latent_dim": int(c.get("latent_dim", N_LATENT))}
        self.stem = nn.Conv1d(2 + N_MCEP + N_BAP + int(c.get("latent_dim", N_LATENT)) + 1, dim, 5)
        self.pulse_in = nn.Sequential(nn.Linear(2 * N_BINS, 128), nn.Linear(128, dim))
        self.stem_norm = ChannelNorm1d(dim)
        self.film = nn.Sequential(nn.Linear(spk, 32), nn.SiLU(), nn.Linear(32, 2 * n * dim))
        self.blocks = nn.ModuleList([Block(dim, mid, ahead=1 if i < 4 else 0) for i in range(n)])
        self.out_norm = ChannelNorm1d(dim)
        self.head = nn.Linear(dim, 6 * N_BINS)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        self.register_buffer("env", torch.from_numpy(make_mel_basis(N_BINS, N_MCEP, FS)).float())
        self.register_buffer("window", torch.hann_window(N_FFT))

    def config(self) -> dict[str, Any]:
        return dict(self._cfg)

    def _stft(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stft(x, N_FFT, HOP, window=self.window, return_complex=True).transpose(1, 2)

    def _pulses(self, log_f0: torch.Tensor, voi: torch.Tensor) -> torch.Tensor:
        """Band-limited pulse train of roughly unit power, following F0 sample by sample."""
        up = lambda v, mode: F.interpolate(v[:, None], scale_factor=HOP_80HZ, mode=mode)[:, 0]  # noqa: E731
        f0 = torch.exp(torch.clamp(up(log_f0, "linear"), 3.85, 6.4))
        theta = torch.cumsum(f0.double() * (2 * math.pi / FS), 1).remainder(2 * math.pi).float()
        k = torch.floor(0.48 * FS / up(torch.exp(torch.clamp(log_f0, 3.85, 6.4)), "nearest") / 1.1)
        s = torch.sin(theta / 2)
        near = s.abs() < 1e-3
        d = torch.where(near, k, torch.sin((k + 0.5) * theta) / (2 * torch.where(near, torch.ones_like(s), s)) - 0.5)
        return d / torch.sqrt(k / 2) * up(voi, "linear")

    def forward(self, log_f0_80, v_80, mcep_80, bap_80, lat_80, energy_80, dec_spk) -> torch.Tensor:
        b, t = log_f0_80.shape
        v = torch.clamp(v_80, 0.0, 1.0)
        x = torch.cat([((log_f0_80 - 5.2) * 2.5)[..., None], v[..., None], mcep_80 * 0.25, bap_80, lat_80, energy_80[..., None]], -1)
        two = lambda a: F.interpolate(a.transpose(1, 2), scale_factor=2, mode="linear")  # noqa: E731
        x = two(x)
        with torch.no_grad():
            pulse = self._stft(self._pulses(log_f0_80, v))[:, : 2 * t]
            noise = self._stft(torch.randn(b, t * HOP_80HZ, device=x.device))[:, : 2 * t]
        p = torch.cat([pulse.real, pulse.imag], -1) * 0.05
        h = self.stem_norm(self.stem(F.pad(x, (2, 2))) + self.pulse_in(p).transpose(1, 2))
        film = self.film(dec_spk).view(b, self.n, 2, self.dim, 1)
        for i, blk in enumerate(self.blocks):
            h = blk(h, film[:, i, 0], film[:, i, 1])
        g_re, g_im, n, a_re, a_im, m = self.head(self.out_norm(h).transpose(1, 2)).float().chunk(6, -1)
        env = torch.exp(torch.clamp(two(mcep_80).transpose(1, 2) @ self.env, -12.0, 6.0) + torch.clamp(m, -6, 6))
        # A Hann-windowed unit-power signal has |STFT| of about sqrt(3/8 * N_FFT); the free part is on the same scale.
        free = torch.complex(a_re, a_im) * math.sqrt(0.375 * N_FFT)
        spec = env * (pulse * torch.complex(1 + g_re, g_im) + noise * torch.exp(torch.clamp(n - 2, -8, 3)) + free)
        spec = torch.cat([spec, torch.zeros_like(spec[:, :1])], 1).transpose(1, 2)
        return torch.clamp(torch.istft(spec, N_FFT, HOP, window=self.window, length=t * HOP_80HZ), -0.99, 0.99)


def build_vocoder(cfg: dict[str, Any] | None) -> nn.Module:
    from .v03 import ChotuV03Vocoder

    return NeuralVocoder(cfg) if (cfg or {}).get("type") == "neural" else ChotuV03Vocoder(cfg)
