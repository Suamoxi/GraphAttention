"""Optional relative-only DiNAT components."""
from __future__ import annotations

from collections.abc import Sequence
from math import isfinite, pi

import torch
from torch import nn


def validate_wavelengths(wavelengths: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(w) for w in wavelengths)
    if not values or any(not isfinite(w) or w <= 0 for w in values):
        raise ValueError("positional_wavelengths must be finite and positive")
    return values


class HeadRMSNorm(nn.Module):
    """Learned per-head scales and FP32 RMS reduction under mixed precision."""

    def __init__(self, heads: int, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(heads, head_dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        y = work * torch.rsqrt(work.square().mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.to(work.dtype)).to(x.dtype)


class ContinuousRoPE(nn.Module):
    """Fixed mixed-direction partial RoPE; wavelengths use the units of coords.

    The scalar periodic box length selects integer reciprocal-lattice modes.
    No partition-dependent normalization or edge-expanded rotations.
    """

    def __init__(
        self, heads: int, head_dim: int, spatial_dim: int, fraction: float,
        wavelengths: Sequence[float],
    ) -> None:
        super().__init__()
        if spatial_dim not in (2, 3):
            raise ValueError("continuous RoPE supports spatial_dim 2 or 3")
        if not isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("rope_fraction must lie in (0, 1]")
        self.pairs = int(head_dim * fraction) // 2
        if not self.pairs:
            raise ValueError("rope_fraction must select at least one pair")
        wavelengths = validate_wavelengths(wavelengths)
        directions = [(1, 0), (0, 1), (1, 1), (1, -1)] if spatial_dim == 2 else [
            (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1),
            (0, 1, 1), (1, -1, 0), (1, 0, -1), (0, 1, -1),
            (1, 1, 1), (1, -1, 1), (1, 1, -1), (-1, 1, 1),
        ]
        waves = []
        for h in range(heads):
            for m in range(self.pairs):
                index = h * self.pairs + m
                d = torch.tensor(directions[index % len(directions)], dtype=torch.float64)
                waves.append(d / d.norm() * (2 * pi / wavelengths[m % len(wavelengths)]))
        self.register_buffer(
            "wavevectors", torch.stack(waves).reshape(heads, self.pairs, spatial_dim).float(),
        )

    def phases(self, coords: torch.Tensor, periodic_length: float | None = None):
        dtype = torch.float64 if coords.dtype == torch.float64 else torch.float32
        x, waves = coords.to(dtype), self.wavevectors.to(dtype)
        if periodic_length is not None:
            length = float(periodic_length)
            if not isfinite(length) or length <= 0:
                raise ValueError("periodic_length must be finite and positive")
            fundamental = 2 * pi / length
            modes = (waves / fundamental).round()
            # Prevent zero modes for wavelengths exceeding the domain size.
            axis = waves.abs().argmax(dim=-1, keepdim=True)
            fallback = torch.zeros_like(modes).scatter_(-1, axis, waves.gather(-1, axis).sign())
            modes = torch.where(modes.abs().sum(-1, keepdim=True) == 0, fallback, modes)
            waves, x = modes * fundamental, torch.remainder(x, length)
        with torch.autocast(device_type=coords.device.type, enabled=False):
            angle = torch.einsum("nd,hpd->nhp", x, waves)
            return angle.cos(), angle.sin()

    def rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        n = 2 * self.pairs
        a, b = x[..., :n].reshape(*x.shape[:-1], self.pairs, 2).unbind(-1)
        y = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1)
        return torch.cat((y.flatten(-2).to(x.dtype), x[..., n:]), dim=-1)

    def forward(self, q, k, coords, periodic_length=None):
        cos, sin = self.phases(coords, periodic_length)
        return self.rotate(q, cos, sin), self.rotate(k, cos, sin)


class RelativeBiasExtension(nn.Module):
    """Residual distance/Fourier bias, initially zero; keeps legacy bias."""

    def __init__(self, spatial_dim, heads, mode, wavelengths):
        super().__init__()
        if mode not in ("distance", "fourier"):
            raise ValueError("invalid relative bias extension")
        waves = validate_wavelengths(wavelengths) if mode == "fourier" else ()
        self.mode = mode
        self.register_buffer("frequencies", torch.tensor([2 * pi / w for w in waves]))
        channels = spatial_dim + 1 + 2 * spatial_dim * len(waves)
        width = max(16, 2 * heads)
        self.net = nn.Sequential(nn.Linear(channels, width), nn.GELU(), nn.Linear(width, heads))
        nn.init.xavier_uniform_(self.net[0].weight)
        nn.init.zeros_(self.net[0].bias)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, displacement):
        features = [displacement, torch.linalg.vector_norm(displacement, dim=-1, keepdim=True)]
        if self.mode == "fourier":
            phase = displacement.unsqueeze(-1) * self.frequencies.to(displacement.dtype)
            features.extend((phase.sin().flatten(-2), phase.cos().flatten(-2)))
        return self.net(torch.cat(features, dim=-1))


class SwiGLUFFN(nn.Module):
    """Pointwise gated FFN, approximately matched in weight count to GELU."""

    def __init__(self, hidden_dim, mlp_ratio, dropout):
        super().__init__()
        width = max(1, round(2 * hidden_dim * mlp_ratio / 3))
        self.in_proj = nn.Linear(hidden_dim, 2 * width)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(width, hidden_dim)
        for layer in (self.in_proj, self.out_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        gate, value = self.in_proj(x).chunk(2, dim=-1)
        return self.out_proj(self.dropout(nn.functional.silu(gate) * value))
