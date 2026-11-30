"""M47.10 common unique-grid, paired-source and per-realization diagnostics."""
from __future__ import annotations

import hashlib
import numpy as np

from scripts.m47_6_spatial_metrics import interior_divcurl
from scripts.m47_7_covariance_metrics import spectral_tensor_audit, aggregate_spectral_tensor
from scripts.m47_9b_boundary_metrics import face_jump_statistics
from scripts.m47_generation_metrics import CHANNELS, population_wasserstein, wasserstein_1d

VELOCITY_CHANNELS = ("u", "v", "w")
PDF_CHANNELS = CHANNELS + VELOCITY_CHANNELS
PDF_EDGES = np.linspace(-8.0, 8.0, 129)


def _rng(seed, key):
    value = int.from_bytes(hashlib.blake2b(f"{seed}\0{key}".encode(), digest_size=8).digest(), "little")
    return np.random.default_rng(value)


def canonical_field(state, grid):
    """Scatter native node order into the full stored or unique Cartesian grid."""
    state = np.asarray(state)
    if state.shape[0] != int(np.prod(grid.source_shape)):
        raise ValueError("state/grid node counts differ")
    flat = np.empty_like(state)
    flat[grid.linear_indices] = state
    return flat.reshape((*grid.source_shape, *state.shape[1:]))


def paired_source(grid, *, seed, key, channels=5):
    """A1 duplicates independently sampled; physical-core draws match A2/A3."""
    core = _rng(seed, key + "/unique").standard_normal((*grid.shape, channels), dtype=np.float32)
    digest = hashlib.sha256(core.tobytes()).hexdigest()
    if grid.periodic_endpoint_mode == "drop_max":
        full = np.empty((*grid.source_shape, channels), dtype=np.float32)
        full[:-1, :-1, :-1] = core
        extra = np.ones(grid.source_shape, dtype=bool)
        extra[:-1, :-1, :-1] = False
        full[extra] = _rng(seed, key + "/extra").standard_normal(
            (int(extra.sum()), channels), dtype=np.float32)
    else:
        full = core
    return full.reshape(-1, channels)[grid.linear_indices], digest


def _unique(full, grid):
    return full[:-1, :-1, :-1] if grid.periodic_endpoint_mode == "drop_max" else full


def admissibility(q):
    flat = np.asarray(q, dtype=np.float64).reshape(-1, 5)
    finite = np.isfinite(flat).all(axis=1)
    rho = flat[:, 0]
    density_ok = np.isfinite(rho) & (rho > 0)
    ok = finite & density_ok
    internal_ok = np.zeros(len(flat), dtype=bool)
    internal = flat[ok, 4] - np.sum(flat[ok, 1:4]**2, axis=1)/(2*flat[ok, 0])
    internal_ok[ok] = np.isfinite(internal) & (internal > 0)
    return {
        "nonfinite_state_fraction": float(np.mean(~finite)),
        "nonpositive_or_nonfinite_density_fraction": float(np.mean(~density_ok)),
        "density_or_internal_energy_invalid_fraction": float(np.mean(~internal_ok)),
        "nonpositive_internal_energy_given_finite_positive_density_fraction": (
            float(np.mean(~internal_ok[ok])) if ok.any() else None),
    }


def diagnose(full, grid, common_grid, *, uref, key, seed=20261116, node_samples=8192):
    if full.shape != (*grid.source_shape, 5) or grid.shape != common_grid.shape:
        raise ValueError("common FFT grid or conservative state shape differs")
    core = _unique(full, grid).astype(np.float64, copy=False)
    row = {"key": key, "unique_admissibility": admissibility(core),
           "stored_admissibility": admissibility(full),
           "spectral": None, "interior_divcurl": None, "face_jumps_velocity": None,
           "face_jumps_conservative": None, "tke_m2_s2": None,
           "duplicate_endpoints_present": grid.periodic_endpoint_mode == "drop_max"}
    q_flat = core.reshape(-1, 5)
    pick = _rng(seed, key + "/pdf").choice(len(q_flat), min(node_samples, len(q_flat)), replace=False)
    pdf = {}
    if np.isfinite(core).all():
        for i, name in enumerate(CHANNELS):
            pdf[name] = q_flat[pick, i].copy()
    if np.isfinite(full).all():
        row["face_jumps_conservative"] = face_jump_statistics(
            full, has_duplicate_endpoints=row["duplicate_endpoints_present"])
    elif np.isfinite(core).all():
        row["face_jumps_conservative"] = face_jump_statistics(core, has_duplicate_endpoints=False)
    if np.isfinite(core).all() and (core[..., 0] > 0).all():
        u = uref*core[..., 1:4]/core[..., 0:1]
        centered = u-u.mean(axis=(0, 1, 2), keepdims=True)
        row["tke_m2_s2"] = float(0.5*np.mean(np.sum(centered**2, axis=-1)))
        row["spectral"] = spectral_tensor_audit(u, common_grid, bins=32)
        row["interior_divcurl"] = interior_divcurl(u, common_grid.spacing)
        if row["duplicate_endpoints_present"] and np.isfinite(full).all() and (full[..., 0] > 0).all():
            v = uref*full[..., 1:4].astype(np.float64)/full[..., 0:1].astype(np.float64)
            row["face_jumps_velocity"] = face_jump_statistics(v, velocity_vector=True)
        else:
            row["face_jumps_velocity"] = face_jump_statistics(u, velocity_vector=True, has_duplicate_endpoints=False)
        for i, name in enumerate(VELOCITY_CHANNELS):
            pdf[name] = u.reshape(-1, 3)[pick, i].copy()
    row["velocity_diagnostics_available"] = row["spectral"] is not None
    return row, pdf


def _stats(values):
    values = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not values.size:
        return {"count": 0, "mean": None, "std": None}
    return {"count": int(values.size), "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if values.size > 1 else None}


def aggregate(rows):
    spectral = [r["spectral"] for r in rows if r.get("spectral") is not None]
    valid = [r for r in rows if r.get("spectral") is not None]
    summary = {
        "requested": len(rows), "velocity_valid": len(valid),
        "spectral": aggregate_spectral_tensor(spectral) if spectral else None,
        "longitudinal_fraction": _stats([r["spectral"]["longitudinal_energy_fraction_integrated"] for r in valid]),
        "cross_cancellation": _stats([r["spectral"]["cross_cancellation_integrated"] for r in valid]),
        "tke_m2_s2": _stats([r["tke_m2_s2"] for r in valid]),
        "divcurl_trim4": _stats([r["interior_divcurl"]["4"]["divergence_to_vorticity_rms"] for r in valid]),
        "divcurl_trim0": _stats([r["interior_divcurl"]["0"]["divergence_to_vorticity_rms"] for r in valid]),
        "unique_invalid_fraction": _stats([r["unique_admissibility"]["density_or_internal_energy_invalid_fraction"] for r in rows]),
        "stored_invalid_fraction": _stats([r["stored_admissibility"]["density_or_internal_energy_invalid_fraction"] for r in rows]),
    }
    for field in ("velocity", "conservative"):
        for metric in ("wrap_over_interior", "duplicate_over_interior"):
            summary[f"{field}_{metric}"] = {
                axis: _stats([r[f"face_jumps_{field}"][axis][metric] for r in rows if r.get(f"face_jumps_{field}") is not None])
                for axis in ("x", "y", "z")}
    return summary


def _pdf(values, mean, scale):
    x = (values-mean)/scale
    counts, _ = np.histogram(x, bins=PDF_EDGES)
    return {"count": int(x.size), "density": (counts/(x.size*np.diff(PDF_EDGES))).tolist(),
            "below_range_fraction": float(np.mean(x < PDF_EDGES[0])),
            "above_range_fraction": float(np.mean(x > PDF_EDGES[-1])),
            "mean": float(np.mean(values)), "std": float(np.std(values))}


def pdf_comparison(refs, gens):
    """Same DNS-derived centering/scaling and bins for every arm/snapshot."""
    out = {}
    for channel in PDF_CHANNELS:
        ref = [r[channel] for r in refs if channel in r]
        gen = [r[channel] for r in gens if channel in r]
        if not ref:
            continue
        r = np.concatenate(ref)
        mean, scale = float(r.mean()), float(r.std())
        if not scale > 0:
            out[channel] = {"reference_mean": mean, "reference_std": scale, "reason": "zero DNS variance"}
            continue
        g = np.concatenate(gen) if gen else None
        out[channel] = {
            "reference_mean": mean, "reference_std": scale,
            "z_edges": PDF_EDGES.tolist(),
            "reference_pooled": _pdf(r, mean, scale),
            "generated_pooled": _pdf(g, mean, scale) if g is not None else None,
            "reference_per_snapshot": [_pdf(x, mean, scale) if channel in row else None
                                       for row in refs for x in [row.get(channel)]],
            "generated_per_snapshot": [
                {**_pdf(row[channel], mean, scale),
                 "wasserstein_over_dns_std": wasserstein_1d(r, row[channel])/scale}
                if channel in row else None for row in gens],
            "pooled_wasserstein_over_dns_std": wasserstein_1d(r, g)/scale if g is not None else None,
        }
    return out
