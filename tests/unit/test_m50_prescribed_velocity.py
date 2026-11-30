"""Same-state signed covariance-rate diagnostics on analytic fields."""
import numpy as np
from scripts.m50_covariance_trajectory import spectral_layout, transform
from scripts.m50_prescribed_velocity import paired_diagnostics, reduce_records


def test_identical_velocity_has_zero_signed_error():
    layout = spectral_layout((4,4,4), (1.,1.,1.))
    rng = np.random.default_rng(42)
    state, target = [transform(rng.normal(size=(3,4,4,4,5)), layout, np.ones(5))
                     for _ in range(2)]
    record = paired_diagnostics(state, target, target, layout)
    for value in record[2][1].values():
        np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(record[4], 0)


def test_paired_rate_sign_and_parseval():
    shape = (8,8,8)
    layout = spectral_layout(shape, (1.,1.,1.))
    i,j,k = np.indices(shape)
    x = np.zeros((2,*shape,5))
    x[:,...,2] = np.sin(2*np.pi*i/8)  # transverse mode
    x[0,...,0] = 1.
    x[1,...,0] = 3.
    a = transform(x, layout, np.ones(5))
    v = transform(.5*x, layout, np.ones(5))
    target = transform(x, layout, np.ones(5))
    record = paired_diagnostics(a,v,target,layout)
    report = reduce_records([record])
    np.testing.assert_allclose(record[2][1]["momentum_band_power"].sum(axis=1)[:,1], -.5)
    np.testing.assert_allclose(record[4], (.25*x**2).mean(axis=(1,2,3,4)))
    np.testing.assert_allclose(
        report["signed_error"]["zero_mode_population_variance"]["mean_rate"][0], -1.)
    assert len(report["per_sample_signed_rate_error"]["momentum_band_power"]) == 2
