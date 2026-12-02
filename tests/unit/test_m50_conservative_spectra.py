import numpy as np
import pytest

from scripts.m50_conservative_spectra import CHANNELS, CAMPAIGN, population, shell_layout, shell_power


def test_campaign_population_count():
    assert sum(len(epochs) for runs in CAMPAIGN.values() for epochs in runs.values()) == 36


def test_single_mode_and_large_constant_background():
    n = 16
    layout = shell_layout((n,)*3, (1.,)*3)
    x = np.indices((n,)*3)[0].reshape(-1)
    q = np.tile((1000.+2*np.cos(2*np.pi*3*x/n))[:, None], (1, len(CHANNELS)))
    p, v = shell_power(q, layout)
    np.testing.assert_allclose(v, 2., rtol=1e-12)
    np.testing.assert_allclose(p[:, 2], 2., rtol=1e-12)
    assert np.max(np.delete(p, 2, axis=1)) < 1e-23
    assert layout["count"].sum() == n**3-1


def test_nyquist_corner_retained():
    n = 8
    layout = shell_layout((n,)*3, (1.,)*3)
    q = ((-1.)**np.indices((n,)*3).sum(0)).reshape(-1, 1)
    p, v = shell_power(np.repeat(q, len(CHANNELS), axis=1), layout)
    shell = int(np.floor(np.sqrt(3*(n//2)**2)+.5))
    np.testing.assert_allclose(p[:, shell-1], 1., atol=1e-15)
    np.testing.assert_allclose(v, 1., atol=1e-15)
    np.testing.assert_allclose(p.sum(1), v)


def test_random_fields_parseval_and_equal_sample_shape():
    n = 8
    layout = shell_layout((n,)*3, (1.,)*3)
    q = np.random.default_rng(42).normal(size=(3, n**3, len(CHANNELS)))
    q[1] *= 3
    q[:, :, 0] = 0.1
    r = population(q, ("a", "b", "c"), layout)
    p, v = np.array(r["shell_power_per_sample"]), np.array(r["spatial_variance_per_sample"])
    np.testing.assert_allclose(v, np.var(q, axis=1), atol=1e-27, rtol=1e-12)
    np.testing.assert_allclose(p.sum(axis=2), v, rtol=1e-12, atol=1e-27)
    np.testing.assert_allclose(r["shell_power_mean"], p.mean(axis=0))
    assert r["normalized_population_power"][0] is None
    assert r["mean_snapshot_normalized_power"][0] is None
    assert r["nonzero_variance_count"] == [0, 3, 3, 3, 3]
    for c in range(1, len(CHANNELS)):
        np.testing.assert_allclose(r["normalized_population_power"][c], p[:, c].mean(0)/v[:, c].mean())
        np.testing.assert_allclose(r["mean_snapshot_normalized_power"][c], (p[:, c]/v[:, c, None]).mean(0))
    assert max(r["parseval_max_relative"]) <= 1e-10


def test_spatial_translation_and_channel_scaling():
    n = 8
    layout = shell_layout((n,)*3, (1.,)*3)
    q = np.random.default_rng(0).normal(size=(*layout["shape"], len(CHANNELS)))
    p, _ = shell_power(q.reshape(-1, len(CHANNELS)), layout)
    translated = np.roll(q, (1, 2, -3), (0, 1, 2))
    factors = np.arange(1., len(CHANNELS)+1)
    pp, _ = shell_power((translated*factors).reshape(-1, len(CHANNELS)), layout)
    np.testing.assert_allclose(pp, p*factors[:, None]**2, rtol=1e-12, atol=1e-15)


def test_reject_incompatible_grid_and_population():
    with pytest.raises(ValueError):
        shell_layout((8, 8, 16), (1.,)*3)
    with pytest.raises(ValueError):
        shell_layout((8,)*3, (1., 1., 1.1))
    layout = shell_layout((8,)*3, (1.,)*3)
    with pytest.raises(ValueError):
        shell_power(np.zeros((12, len(CHANNELS))), layout)
    with pytest.raises(ValueError):
        shell_power(np.full((8**3, len(CHANNELS)), np.nan), layout)
    with pytest.raises(ValueError):
        population([np.zeros((8**3, len(CHANNELS)))], ("a", "b"), layout)
