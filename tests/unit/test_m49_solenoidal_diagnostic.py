"""Reference cases for real Fourier projection and energy closure."""
import numpy as np
from scripts.m49_solenoidal_diagnostic import decompose


def test_transverse_and_longitudinal_modes():
    n = 8
    phase = 2 * np.pi * np.arange(n) / n
    wave = np.broadcast_to(np.sin(phase)[:, None, None], (n, n, n))
    u = np.zeros((n, n, n, 3))
    u[..., 0] = 2 * wave
    u[..., 1] = 3 * wave
    u[..., 2] = 7  # mean must be removed
    raw, filtered, sol, energy = decompose(u, (1., 1., 1.))
    np.testing.assert_allclose(raw, filtered, atol=1e-12)
    np.testing.assert_allclose(sol[..., 0], 0, atol=1e-12)
    np.testing.assert_allclose(sol[..., 1], 3 * wave, atol=1e-12)
    np.testing.assert_allclose(sol[..., 2], 0, atol=1e-12)
    np.testing.assert_allclose(
        [energy["total"], energy["solenoidal"], energy["dilatational"],
         energy["excluded_nyquist"]], [3.25, 2.25, 1., 0.], atol=1e-12)


def test_mixed_nyquist_planes_are_excluded_not_counted_as_dilatational():
    n = 8
    i, j, k = np.indices((n, n, n))
    u = np.zeros((n, n, n, 3))
    u[..., 0] = (-1.)**i * np.cos(2*np.pi*j/n)
    u[..., 2] = np.sin(2*np.pi*j/n)
    _, filtered, sol, e = decompose(u, (1., 1., 1.))
    np.testing.assert_allclose(filtered[..., 0], 0, atol=1e-12)
    np.testing.assert_allclose(sol, filtered, atol=1e-12)
    np.testing.assert_allclose(
        [e["total"], e["excluded_nyquist"], e["solenoidal"], e["dilatational"]],
        [.5, .25, .25, 0.], atol=1e-12)


def test_oblique_mode_with_anisotropic_spacing():
    n = 8
    i, j, k = np.indices((n, n, n))
    w = np.sin(2*np.pi*(i+j)/n)
    u = w[..., None] * np.array([1., -2., 0.])
    _, filtered, sol, e = decompose(u, (1., 2., 3.))
    np.testing.assert_allclose(sol, filtered, atol=1e-12)
    np.testing.assert_allclose(e["dilatational"], 0, atol=1e-12)
