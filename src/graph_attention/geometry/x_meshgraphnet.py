"""Nested point subsets and sparse multiscale edges for a mesh-native X-MGN."""

from __future__ import annotations

import math

import numpy as np
import torch


def _knn_pairs(points: np.ndarray, ids: np.ndarray, k: int, boxsize: float | None):
    """Directed kNN, symmetrized; stable point ordering before tree construction."""
    if len(ids) < 2:
        return np.empty(0, dtype=np.int64)
    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise ImportError("X-MGN geometry requires scipy; install graph-attention[xmgn]") from exc
    n = len(points)
    degree = min(k, len(ids) - 1)
    tree = cKDTree(points[ids], boxsize=boxsize)
    nearest = tree.query(points[ids], k=degree + 1, workers=1)[1]
    row = np.arange(len(ids))[:, None]
    valid = nearest != row
    valid &= np.cumsum(valid, axis=1) <= degree
    source = ids[nearest[valid]]
    target = np.broadcast_to(ids[:, None], nearest.shape)[valid]
    return np.concatenate((target * n + source, source * n + target))


def build_xmgn_edge_index(
    coords: torch.Tensor,
    edge_index: torch.Tensor,
    *,
    levels: int = 3,
    coarsening_factor: int = 2,
    k: int = 6,
    fine_knn: bool = False,
    periodic_length: float | None = None,
) -> torch.Tensor:
    """Union native fine edges (or fine kNN) and nested coarse kNN edges.

    All levels use original node IDs. Voxel representatives are selected in
    coordinate-lexicographic order from the preceding level. This is a
    mesh-native adaptation, not the paper's CAD resampling algorithm.
    The CPU tree construction is intended to run once per cached mesh, never
    in the network or ODE solver. Periodic kNN uses a cubic torus.
    """
    if any(type(v) is not int or v < minimum for v, minimum in
           ((levels, 1), (coarsening_factor, 2), (k, 1))):
        raise ValueError("levels >= 1, coarsening_factor >= 2 and k >= 1 required")
    if coords.ndim != 2 or not coords.is_floating_point() or not len(coords):
        raise ValueError("expected nonempty floating coordinates [N,D]")
    if not torch.isfinite(coords).all():
        raise ValueError("nonfinite coordinates")
    n, dim = coords.shape
    if dim < 1:
        raise ValueError("empty spatial dimension")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2 or edge_index.dtype != torch.long:
        raise ValueError("edge_index must have shape [2,E] and dtype long")
    if edge_index.numel() and (int(edge_index.min()) < 0 or int(edge_index.max()) >= n):
        raise ValueError("invalid edge node index")
    x = coords.detach().cpu().double().numpy()
    points = x - x.min(axis=0)
    boxsize = None
    if periodic_length is not None:
        boxsize = float(periodic_length)
        if not math.isfinite(boxsize) or boxsize <= 0:
            raise ValueError("positive finite periodic length required")
        points = np.remainder(points, boxsize)
        span = np.full(dim, boxsize)
    else:
        span = points.max(axis=0)
        span[span == 0] = 1.0

    # Sorting by geometry makes selection independent of mesh exporter order
    # for distinct node coordinates. Coarse nodes are nested by construction.
    ids = np.lexsort(tuple(points[:, i] for i in reversed(range(dim))))
    if fine_knn:
        keys = [_knn_pairs(points, ids, k, boxsize)]
    else:
        edges = edge_index.detach().cpu().numpy()
        keys = [edges[1] * n + edges[0]]
    nominal_side = n ** (1.0 / dim)
    for level in range(1, levels):
        bins = max(1, round(nominal_side / coarsening_factor**level))
        # Tolerance protects integer Cartesian cell boundaries in float32 meshes.
        cells = np.floor(points[ids] / span * bins + 1.0e-6).astype(np.int64)
        cells = np.clip(cells, 0, bins - 1)
        _, representatives = np.unique(cells, axis=0, return_index=True)
        ids = ids[np.sort(representatives)]
        if len(ids) < 2:
            break
        keys.append(_knn_pairs(points, ids, k, boxsize))

    unique = np.unique(np.concatenate(keys))
    source, target = unique % n, unique // n
    keep = source != target
    return torch.from_numpy(np.stack((source[keep], target[keep]))).long().to(edge_index.device)
