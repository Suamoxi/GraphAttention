"""Analytical matched-noise, unique-grid and sampler input regression checks."""
import numpy as np
import pytest
import torch

from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
from graph_attention.data import SyntheticMeshDataset
from graph_attention.tasks import FlowMatchingTask
from scripts.m47_10_metrics import paired_source, canonical_field, diagnose, pdf_comparison
from scripts.m47_9b_boundary_metrics import face_jump_statistics


def test_paired_core_independent_extra_nodes_in_arbitrary_native_order():
    full = np.stack(np.meshgrid(*([np.arange(9)]*3), indexing="ij"), -1).reshape(-1, 3)
    unique = full[(full < 8).all(axis=1)]
    rng = np.random.default_rng(42)
    a = infer_cartesian_grid_3d(full[rng.permutation(len(full))], periodic_endpoint_mode="drop_max")
    b = infer_cartesian_grid_3d(unique[rng.permutation(len(unique))], periodic_endpoint_mode="none")
    xa, da = paired_source(a, seed=42, key="draw")
    xb, db = paired_source(b, seed=42, key="draw")
    fa, fb = canonical_field(xa, a), canonical_field(xb, b)
    assert da == db and np.array_equal(fa[:-1, :-1, :-1], fb)
    assert not np.array_equal(fa[0, :-1, :-1], fa[-1, :-1, :-1])
    assert paired_source(b, seed=42, key="another")[1] != db


def test_unique_boundary_does_not_invent_duplicate_error():
    u = np.random.default_rng(1).normal(size=(8, 8, 8, 3))
    full = np.pad(u, ((0,1),(0,1),(0,1),(0,0)), mode="wrap")
    a = face_jump_statistics(full, velocity_vector=True)
    b = face_jump_statistics(u, velocity_vector=True, has_duplicate_endpoints=False)
    for axis in a:
        assert a[axis]["duplicate_over_interior"] == 0
        assert b[axis]["duplicate_over_interior"] is None
        assert a[axis]["wrap_over_interior"] == b[axis]["wrap_over_interior"]


def test_pdf_common_dns_scaling_and_snapshot_alignment():
    x = np.arange(16, dtype=float)
    result = pdf_comparison([{"rho": x}, {"rho": x+1}], [{"rho": x}, {}])["rho"]
    assert result["generated_per_snapshot"][1] is None
    assert result["reference_std"] > 0
    assert result["pooled_wasserstein_over_dns_std"] >= 0


def test_explicit_ode_source_is_preserved_by_zero_velocity():
    class Zero(torch.nn.Module):
        def forward(self, inputs, **kwargs):
            return torch.zeros_like(inputs)
    ds = SyntheticMeshDataset(num_samples=2, spatial_dim=2, seed=7)
    task = FlowMatchingTask(state_fields=("rho", "momentum"))
    batch = task.pack_and_prepare([ds[0]], ds.field_catalog)
    x = torch.randn_like(batch.inputs)
    result = task.sample_standardized(Zero(), batch, steps=2, initial_source=x)
    assert torch.equal(result, x)
    with pytest.raises(ValueError, match="initial_source"):
        task.sample_standardized(Zero(), batch, steps=2, initial_source=x[:-1])
