"""Numerical reference tests for M50 population-level statistical diagnostics."""
import numpy as np
import pytest

from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d
from scripts.m50_population_audit import (
    canonical_indices, snapshot_pdf, summarize_variable, temporal_acf, add_physical_energies,
    validate_m49_report,
)


def test_unique_order_is_independent_of_storage_permutation():
    coords = np.indices((4, 4, 4)).reshape(3, -1).T
    perm = np.random.default_rng(42).permutation(len(coords))
    grid = infer_cartesian_grid_3d(coords[perm], periodic_endpoint_mode="drop_max")
    np.testing.assert_array_equal(coords[perm][canonical_indices(grid)],
                                  np.indices((3, 3, 3)).reshape(3, -1).T)
    unique = infer_cartesian_grid_3d(coords[perm][canonical_indices(grid)])
    np.testing.assert_array_equal(canonical_indices(unique), np.arange(27))


def test_exact_variance_decomposition_and_snapshot_standardization():
    x = np.array([[-2., 0., 2.], [8., 10., 12.]])
    norm = dict(mean=float(x.mean()), std=float(x.std()))
    records = [snapshot_pdf(row, norm) for row in x]
    result = summarize_variable(records)
    np.testing.assert_allclose(result["pooled_variance"], x.var())
    np.testing.assert_allclose(result["within_snapshot_variance"], 8 / 3)
    np.testing.assert_allclose(result["between_snapshot_variance"], 25.)
    assert records[0]["standardized"]["counts"] == records[1]["standardized"]["counts"]
    assert records[0]["centered"]["counts"] == records[1]["centered"]["counts"]
    assert records[0]["raw"]["counts"] != records[1]["raw"]["counts"]
    assert result["pdfs"]["raw"]["count"] == 6


def test_tails_and_constant_fields_are_not_silently_discarded():
    norm = dict(mean=0., std=1.)
    r = snapshot_pdf(np.array([-12., 0., 12.]), norm)
    assert r["raw"]["below"] == r["raw"]["above"] == 1
    assert sum(r["raw"]["counts"]) == 1
    c = snapshot_pdf(np.ones(4), norm)
    assert c["standardized"] is None
    assert c["skewness"] is None and c["kurtosis"] is None
    assert summarize_variable([c])["pdfs"]["standardized"] is None


def test_temporal_acf_requires_uniform_chronological_snapshots():
    ids = ["solut_hit_00000100", "solut_hit_00000110", "solut_hit_00000120"]
    result = temporal_acf(ids, [1., 2., 3.])
    assert result["snapshot_index_stride"] == 10
    np.testing.assert_allclose(result["autocorrelation"], [1., 0., -.5])
    assert temporal_acf(ids[::-1], [1., 2., 3.])["status"] == "not_uniform_chronological"
    assert temporal_acf(ids, [1., 1., 1.])["status"] == "constant"


def test_energy_decomposition_is_per_realization_not_product_of_means():
    records = [dict(sample_id="a", tke_m2_s2=2., dilatational_energy_fraction=.5),
               dict(sample_id="b", tke_m2_s2=10., dilatational_energy_fraction=.1)]
    report = add_physical_energies(dict(per_sample=records), ["a", "b"])
    assert report["snapshot_energy_statistics"]["dilatational_tke_m2_s2"]["mean"] == 1.
    assert report["snapshot_energy_statistics"]["solenoidal_tke_m2_s2"]["mean"] == 5.


def test_legacy_report_requires_independently_verified_original_mesh():
    metrics = dict(protocol="m49_validation_checkpoint_v1", epoch=250,
                   source_checkpoint="epoch_0250.pt", sampling_steps=50, sampling_seed=5678,
                   reference_split="validation", comparison_mode="unpaired_population",
                   reference=dict(count=1, per_sample=[dict(sample_id="ref")]),
                   generated=dict(count=1, per_sample=[dict(sample_id="gen")]))
    kwargs = dict(epoch=250, reference_ids=("ref",), generated_ids=("gen",))
    assert validate_m49_report(metrics, policy="keep", node_count=33**3, **kwargs) == (
        "legacy_fixed_33_cube_verified")
    with pytest.raises(ValueError, match="missing endpoint metadata"):
        validate_m49_report(metrics, policy="periodic_quotient", node_count=32**3, **kwargs)
    with pytest.raises(ValueError, match="native topology"):
        validate_m49_report(metrics, policy="keep", node_count=32**3, **kwargs)
    modern = dict(metrics, periodic_endpoint_policy="periodic_quotient",
                  model_node_count=32**3, periodic_wrap_edges=True,
                  endpoint_values_lifted_for_diagnostics=True)
    assert validate_m49_report(modern, policy="periodic_quotient", node_count=32**3, **kwargs) == (
        "explicit_report_metadata")
    with pytest.raises(ValueError, match="topology mismatch"):
        validate_m49_report(modern, policy="keep", node_count=33**3, **kwargs)
    with pytest.raises(ValueError, match="topology mismatch"):
        validate_m49_report(dict(metrics, periodic_endpoint_policy=None),
                            policy="keep", node_count=33**3, **kwargs)
    with pytest.raises(ValueError, match="population mismatch"):
        validate_m49_report(metrics, policy="keep", node_count=33**3,
                            **dict(kwargs, generated_ids=("other",)))
    with pytest.raises(ValueError, match="protocol mismatch"):
        validate_m49_report(metrics, policy="keep", node_count=33**3,
                            **dict(kwargs, epoch=500))
