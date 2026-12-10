"""Numerical checks of spectral and correlation conventions before GPU replay."""
import numpy as np

from graph_attention.evaluation.spectra_3d import (
    infer_cartesian_grid_3d, sample_velocity_energy_spectra_3d)
from scripts.cedar_a9_trajectory_metrics import (
    PeriodicDiagnostics, first_zero_integral, gram_summary, phase_summary, population)


def test_periodic_sinusoid_matches_reference_spectrum_and_correlation():
    n=32
    x=np.arange(n)/n
    coords=np.stack(np.meshgrid(x,x,x,indexing="ij"),axis=-1).reshape(-1,3)
    grid=infer_cartesian_grid_3d(coords)
    names=("rho","rhou","rhov","rhow","rhoE")
    state=np.zeros((n**3,5))
    state[:,0]=1.
    state[:,4]=10.
    state[:,1]=np.sin(4*np.pi*coords[:,0])
    diag=PeriodicDiagnostics(grid,2.,names)
    row,f=diag.measure(state)
    k,E=sample_velocity_energy_spectra_3d(state[None],grid,names,num_k_bins=15)
    np.testing.assert_allclose(row["E_m3_per_s2"],4*E[0],rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(row["tke_m2_s2"],1.)
    np.testing.assert_allclose(row["exact_band_energy_m2_s2"],[1.,0.,0.],atol=1e-12)
    expected=(np.cos(4*np.pi*np.arange(17)/32)+2.)/3.
    np.testing.assert_allclose(row["velocity_correlation"]["correlation"],expected,atol=1e-12)
    assert row["velocity_correlation"]["censored"]
    repeated=population([row,row],[f,f],diag)
    np.testing.assert_allclose(repeated["pairwise_common_lattice"]["mean"],1.)
    np.testing.assert_allclose(repeated["pairwise_low_modes"]["mean"],1.)
    assert repeated["tke_m2_s2"]["std"]==0.


def test_integral_zero_crossing_and_pairwise():
    r=first_zero_integral([1.,.5,-.5])
    np.testing.assert_allclose(r["integral_nodes"],.875)
    np.testing.assert_allclose(r["first_zero_nodes"],1.5)
    assert not r["censored"]
    p=gram_summary(np.array([[1.,0.],[-1.,0.],[0.,1.]]))
    assert p["pairs"]==3
    np.testing.assert_allclose(p["mean"],-1/3)
    z=np.array([[[1.+0j]],[[0+1j]],[[-1.+0j]],[[0-1j]]])
    r=phase_summary(z,np.array([2.]))
    assert r["low"]["mean_resultant"]==0.


def test_nonpositive_density_is_not_clipped():
    n=32
    x=np.arange(n)/n
    grid=infer_cartesian_grid_3d(np.stack(np.meshgrid(x,x,x,indexing="ij"),axis=-1).reshape(-1,3))
    diag=PeriodicDiagnostics(grid,1.,("rho","rhou","rhov","rhow","rhoE"))
    state=np.ones((n**3,5))
    state[0,0]=-1.
    row,f=diag.measure(state)
    assert not row["valid"] and row["invalid_nodes"]==1
    assert "tke_m2_s2" not in row
