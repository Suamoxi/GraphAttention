"""Coordinate-derived integer geometry on a complete uniform cubic torus."""
from __future__ import annotations

import math
import torch


def periodic_lattice(coords: torch.Tensor, length: float) -> tuple[torch.Tensor, int]:
    """Map [B,N,3] coordinates to lattice representatives, not exporter IDs."""
    if coords.ndim != 3 or coords.shape[-1] != 3 or not coords.is_floating_point():
        raise ValueError("expected floating [B,N,3] periodic coordinates")
    if not math.isfinite(length) or length <= 0 or not torch.isfinite(coords).all():
        raise ValueError("finite coordinates and positive physical period required")
    n = coords.shape[1]
    side = round(n ** (1 / 3))
    if side < 2 or side ** 3 != n or not coords.shape[0]:
        raise ValueError("require a complete unique-node cubic lattice")
    x = coords.detach().double()
    scaled = (x - x.amin(dim=1, keepdim=True)) * (side / length)
    ijk = scaled.round().long()
    if (torch.any((scaled - ijk).abs() > 5e-4)
            or torch.any(ijk < 0) or torch.any(ijk >= side)):
        raise ValueError("coordinates do not match the specified periodic lattice")
    ids = (ijk[..., 0] * side + ijk[..., 1]) * side + ijk[..., 2]
    expected = torch.arange(n, device=coords.device).expand_as(ids)
    if not torch.equal(ids.sort(dim=1).values, expected):
        raise ValueError("periodic lattice has duplicate or missing nodes")
    return ijk, side


def canonical_lattice_order(lattice: torch.Tensor, side: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather into Cartesian order, then restore native order.

    Input is the integer lattice already qualified by periodic_lattice.
    Both maps are coordinate-derived; ids are a bijection in each graph.
    """
    ids = (lattice[..., 0] * side + lattice[..., 1]) * side + lattice[..., 2]
    native = torch.arange(ids.shape[1], device=ids.device).expand_as(ids)
    order = torch.empty_like(ids).scatter_(1, ids, native)
    return order, ids


def canonical_displacement_index(qi: torch.Tensor, ki: torch.Tensor, side: int) -> torch.Tensor:
    """Minimum-image table index for canonical Cartesian query/key indices."""
    plane = side * side
    dx = (ki // plane - qi // plane).remainder(side)
    dy = (ki // side - qi // side).remainder(side)
    dz = (ki - qi).remainder(side)
    return (dx * side + dy) * side + dz


def minimum_image_table(side: int, length: float, *, device, dtype) -> torch.Tensor:
    """One row for every integer source-minus-query displacement modulo side."""
    a = torch.arange(side, device=device)
    d = torch.cartesian_prod(a, a, a)
    # Even-grid half-period tie maps to -L/2, just as edge_relative_displacement.
    return ((d + side // 2).remainder(side) - side // 2).to(dtype) * (length / side)


def pair_displacement_indices(query: torch.Tensor, key: torch.Tensor, side: int) -> torch.Tensor:
    """[B,Q,K] indices; call only on a bounded query tile."""
    dx = (key[:, None, :, 0] - query[:, :, None, 0]).remainder(side)
    dy = (key[:, None, :, 1] - query[:, :, None, 1]).remainder(side)
    dz = (key[:, None, :, 2] - query[:, :, None, 2]).remainder(side)
    return (dx * side + dy) * side + dz


def periodic_rope_phases(lattice: torch.Tensor, side: int, harmonics: tuple[int, ...], *, dtype):
    """Axis-major Fourier phases, one pair per integer harmonic and axis."""
    if (not harmonics or any(type(m) is not int or m <= 0 for m in harmonics)
            or len(set(harmonics)) != len(harmonics) or 2 * max(harmonics) >= side):
        raise ValueError("RoPE requires distinct positive integer harmonics below Nyquist")
    m = torch.tensor(harmonics, device=lattice.device, dtype=torch.float64)
    phase = (lattice.double().unsqueeze(-1) * (2 * math.pi / side) * m).flatten(-2)
    return phase.cos().to(dtype), phase.sin().to(dtype)
