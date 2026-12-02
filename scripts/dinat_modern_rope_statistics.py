"""Measure physical attention-edge scales and propose periodic RoPE modes.

Reads a frozen M49-style resolved config and its train membership; writes only
a JSON report. Does not train, change data, or depend on a GPU.
"""
from __future__ import annotations

import argparse
import json
from math import pi
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from graph_attention.geometry.relative import (
    edge_relative_displacement, periodic_length_from_mesh_metadata,
)
from graph_attention.models.dinat_modern import ContinuousRoPE
from graph_attention.training.data_pipeline import GraphTaskCollator


def quantiles(x: torch.Tensor) -> dict[str, float] | None:
    if x.numel() == 0:
        return None
    levels = torch.tensor([.1, .5, .9, .99], dtype=torch.float64)
    values = torch.quantile(x.to(torch.float64), levels)
    return dict(zip(("p10", "p50", "p90", "p99"),
                    (float(v) for v in values), strict=True))


def select_edges(edges: torch.Tensor, maximum: int) -> torch.Tensor:
    count = edges.shape[1]
    if count <= maximum:
        return edges
    # Deterministic spread through the frozen edge ordering.
    picks = torch.linspace(0, count - 1, maximum, dtype=torch.float64).round().long()
    return edges[:, picks]


def periodic_cut_locus(coords, edges, length):
    """Audit every edge, not just the directional-projection sample."""
    if length is None:
        return None
    maximum = 0.0
    near = 0
    total = int(edges.shape[1])
    tolerance = 1e-6 * length
    for part in edges.split(65536, dim=1):
        if not part.numel():
            continue
        delta = edge_relative_displacement(coords, part, periodic_length=length)
        absolute = delta.abs()
        maximum = max(maximum, float(absolute.max()))
        near += int(((absolute - length / 2).abs() <= tolerance).any(dim=1).sum())
    return dict(
        total_directed_edges=total,
        max_absolute_component=maximum,
        max_absolute_component_over_box=maximum / length,
        minimum_margin_to_half_box=length / 2 - maximum,
        near_half_box_tolerance=tolerance,
        near_half_box_edge_count=near,
    )


def phase_summary(displacement, wavevectors, periodic_length):
    # Match the integer reciprocal lattice rounding/fallback in ContinuousRoPE.
    waves = wavevectors.double()
    if periodic_length is not None:
        fundamental = 2*pi / periodic_length
        modes = (waves / fundamental).round()
        axis = waves.abs().argmax(dim=-1, keepdim=True)
        fallback = torch.zeros_like(modes).scatter_(
            -1, axis, waves.gather(-1, axis).sign())
        modes = torch.where(modes.abs().sum(-1, keepdim=True) == 0,
                            fallback, modes)
        waves = modes * fundamental
    else:
        modes = None
    # Limit peak diagnostic memory; report each distinct effective vector.
    unique = torch.unique(waves.reshape(-1, waves.shape[-1]), dim=0)
    entries = []
    for vector in unique:
        raw = (displacement @ vector).abs()
        wrapped = ((displacement @ vector + pi).remainder(2*pi) - pi).abs()
        entry = dict(
            wavevector=vector.tolist(),
            wavelength=float(2*pi / vector.norm()),
            phase_absolute=quantiles(raw),
            phase_wrapped_absolute=quantiles(wrapped),
            fraction_above_pi=float((raw > pi).double().mean()),
            fraction_near_zero_wrapped=float((wrapped < .1).double().mean()),
        )
        if modes is not None:
            entry["integer_mode"] = (vector / fundamental).round().long().tolist()
        entries.append(entry)
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, required=True,
                        help="Existing frozen M49 run containing resolved_config.yaml and split manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-edges", type=int, default=100000)
    parser.add_argument("--target-phase", type=float, default=1.0,
                        help="Target phase increment in radians at the sampled projected scale")
    args = parser.parse_args()
    if args.max_edges < 100 or not 0 < args.target_phase <= pi:
        parser.error("max-edges must be >=100 and target-phase must lie in (0,pi]")
    source = args.reference_run.resolve()
    cfg = OmegaConf.load(source / "resolved_config.yaml")
    split = json.loads((source / "dataset_split_manifest.json").read_text())
    dataset = instantiate(cfg.data)
    task = instantiate(cfg.task)
    train_ids = split["train_ids"]
    if not train_ids:
        raise ValueError("empty frozen training population")
    by_id = {sid: index for index, sid in enumerate(dataset.sample_ids)}
    index = by_id[train_ids[0]]
    collator = GraphTaskCollator(task, dataset.field_catalog, cfg.geometry)
    batch = collator([dataset[index]])
    coords = batch.coords.detach().to(device="cpu", dtype=torch.float64)
    periodic_length = periodic_length_from_mesh_metadata(
        getattr(batch.source, "mesh_metadata", ())
    )
    dimension = coords.shape[1]
    # Reuse actual direction construction from the current model, rather than
    # defining a second independent directional convention.
    heads = int(cfg.model.num_heads)
    head_dim = int(cfg.model.hidden_dim) // heads
    provisional = (.05, .2, .8)
    wavevectors = ContinuousRoPE(heads, head_dim, dimension, .5, provisional).wavevectors
    directions = wavevectors.double().flatten(0, 1)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    directions = torch.unique(directions.round(decimals=6), dim=0)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    report = dict(
        protocol="dinat_modern_rope_mesh_statistics_v1",
        reference_run=str(source), sample_id=train_ids[0],
        coordinate_units="task-nondimensionalized physical coordinates",
        node_count=int(coords.shape[0]), dimension=dimension,
        periodic_length_nondimensional=periodic_length,
        max_sampled_edges=args.max_edges, target_phase_radians=args.target_phase,
        modes_are_proposals_not_qualified=True, topologies={},
        num_heads=heads, head_dim=head_dim, rope_fraction=.5,
        provisional_wavelengths=list(provisional),
    )
    topologies = {"local": batch.edge_index, **batch.attention_edge_indices}
    for name, edges in topologies.items():
        edges = edges.cpu()
        cut_locus = periodic_cut_locus(coords, edges, periodic_length)
        edges = select_edges(edges, args.max_edges)
        displacement = edge_relative_displacement(
            coords, edges, periodic_length=periodic_length,
        )
        radii = torch.linalg.vector_norm(displacement, dim=-1)
        projection = (displacement @ directions.T).abs()
        positive = projection[projection > 1e-12]
        metrics = dict(
            sampled_edges=int(edges.shape[1]),
            length=quantiles(radii),
            absolute_directional_projection_nonzero=quantiles(positive),
            positive_projection_fraction=float((projection > 1e-12).double().mean()),
            periodic_cut_locus=cut_locus,
            provisional_phase_by_wavevector=phase_summary(displacement, wavevectors, periodic_length),
        )
        report["topologies"][name] = metrics
    candidates = []
    for topology, level in (("local", "p50"), ("dilated", "p50"),
                            ("dilated", "p90")):
        values = report["topologies"].get(topology, {}).get("absolute_directional_projection_nonzero")
        if not values:
            continue
        separation = values[level]
        if separation <= 0:
            continue
        desired_wavelength = 2*pi*separation/args.target_phase
        entry = dict(topology=topology, quantile=level,
                     projected_length=separation,
                     desired_wavelength=desired_wavelength)
        if periodic_length is not None:
            integer_mode = max(1, round(periodic_length / desired_wavelength))
            entry.update(integer_axis_mode=integer_mode,
                         snapped_axis_wavelength=periodic_length/integer_mode,
                         snapped_axis_phase_at_scale=2*pi*integer_mode*separation/periodic_length)
        candidates.append(entry)
    report["candidate_wavelengths"] = candidates
    if candidates:
        candidate_waves = tuple(entry["desired_wavelength"] for entry in candidates)
        candidate_vectors = ContinuousRoPE(heads, head_dim, dimension, .5, candidate_waves).wavevectors
        for name, edges in topologies.items():
            sample_edges = select_edges(edges.cpu(), args.max_edges)
            delta = edge_relative_displacement(coords, sample_edges, periodic_length=periodic_length)
            report["topologies"][name]["candidate_phase_by_wavevector"] = phase_summary(
                delta, candidate_vectors, periodic_length,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite: {args.output}")
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
