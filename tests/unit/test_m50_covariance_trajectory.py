"""Numerical reference cases for M50 accepted-state trajectory measurements."""
import numpy as np

from scripts.m50_covariance_trajectory import (
    spectral_layout, transform, bilinear, observed, linear_path, aggregate,
)


def test_anisotropic_scaling_and_helmholtz_power():
    n = 8
    shape = (n,)*3
    layout = spectral_layout(shape, (1.,)*3)
    i, j, k = np.indices(shape)
    w = np.sin(2*np.pi*i/n)
    x = np.zeros((1,*shape,5))
    x[...,0] = 7.
    x[...,1] = 2*w
    x[...,2] = 3*w
    a = transform(x, layout, np.array([1.,2.,1.,1.,1.]))
    q = bilinear(a,a,layout)
    np.testing.assert_allclose(q["zero_mode_second_moment"][0], [49.,0.,0.,0.,0.], atol=1e-12)
    np.testing.assert_allclose(q["within_snapshot_variance"][0], [0.,2.,4.5,0.,0.], atol=1e-12)
    np.testing.assert_allclose(q["momentum_band_power"].sum(axis=1)[0], [12.5,4.5,8.], atol=1e-12)
    np.testing.assert_allclose(q["momentum_excluded_nyquist_power"], 0., atol=1e-12)


def test_nyquist_plane_exclusion_does_not_remove_standardized_power():
    n = 8
    layout = spectral_layout((n,)*3,(1.,)*3)
    i,j,k = np.indices((n,)*3)
    x = np.zeros((1,n,n,n,5))
    x[...,1] = (-1.)**i
    a = transform(x,layout,np.ones(5))
    q = bilinear(a,a,layout)
    np.testing.assert_allclose(q["within_snapshot_variance"][0,1],1.)
    np.testing.assert_allclose(q["momentum_excluded_nyquist_power"],1.)
    np.testing.assert_allclose(q["momentum_band_power"],0.,atol=1e-12)


def test_reference_interpolation_and_instantaneous_derivative():
    shape = (6,8,10)
    layout = spectral_layout(shape,(1.,2.,3.))
    rng = np.random.default_rng(42)
    x,y = rng.normal(size=(2,2,*shape,5))
    scales = np.array([.5,2.,3.,1.,4.])
    a,b = (transform(u,layout,scales) for u in (x,y))
    t = .37
    q,rate = linear_path(a,b,layout,t)
    direct,drate = observed(transform((1-t)*x+t*y,layout,scales),
                            transform(y-x,layout,scales),layout)
    for key in q:
        np.testing.assert_allclose(q[key],direct[key],rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(rate[key],drate[key],rtol=1e-10,atol=1e-12)
    q2,r2 = observed(a,transform(.3*x,layout,scales),layout)
    for key in q2:
        factor = .3 if key=="zero_mode_mean" else .6
        np.testing.assert_allclose(r2[key],factor*q2[key],rtol=1e-10,atol=1e-12)


def test_population_zero_mode_variance_and_rate():
    shape = (4,)*3
    layout = spectral_layout(shape,(1.,)*3)
    x = np.zeros((2,*shape,5))
    x[0,...,0] = 1.
    x[1,...,0] = 3.
    a = transform(x,layout,np.ones(5))
    result = aggregate([observed(a,a,layout)])
    np.testing.assert_allclose(result["zero_mode_population_variance"]["mean"],[1.,0.,0.,0.,0.])
    np.testing.assert_allclose(result["zero_mode_population_variance"]["mean_rate"],[2.,0.,0.,0.,0.])
