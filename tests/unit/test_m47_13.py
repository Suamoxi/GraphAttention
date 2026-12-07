"""M47.13 scientific reference checks; run on CPU inside Grace allocation."""
import numpy as np
import torch

from scripts.m50_covariance_trajectory import spectral_layout, transform, observed, bilinear
from scripts.m47_13_trajectory import alignment, zero_mode_budget, expected_zero_variance, pdf_report
from scripts.m47_13_diversity import (
    phase_modes, phase_matrix, phase_concentration, velocity_features,
    periodic_correlation, convergence,
)
from scripts.m47_13_campaign import impose_mean, MeanVelocity, thin, tasks


def test_alignment_and_zero_mode_rate():
    shape=(8,)*3
    x=np.random.default_rng(42).normal(size=(1,*shape,5))
    layout=spectral_layout(shape,(1.,)*3)
    a=transform(x,layout,np.ones(5))
    for sign in (-1,1):
        v=transform(sign*2*x,layout,np.ones(5))
        q,r=observed(a,v,layout)
        angle=alignment(q,r,bilinear(v,v,layout))["cosine"]
        np.testing.assert_allclose(angle[np.isfinite(angle)],sign,atol=1e-12)
    means=np.array([[1.,0.],[3.,0.]])
    z=zero_mode_budget(means,2*means)
    np.testing.assert_allclose(z["variance"],[1.,0.])
    np.testing.assert_allclose(z["variance_rate"],[4.,0.])
    assert z["lambda_rate"][0]==2 and np.isnan(z["lambda_rate"][1])
    np.testing.assert_allclose(expected_zero_variance(512,means,0),[1/512]*2)
    np.testing.assert_allclose(expected_zero_variance(512,means,1),[1.,0.])


def test_pdf_and_cohort():
    a=np.random.default_rng(43).normal(size=(100,5))
    p=pdf_report([a],[a+1])
    for c,r in p["channels"].items():
        np.testing.assert_allclose(r["wasserstein_standardized"],1.)
        assert sum(r["generated"]["counts"])+r["generated"]["below"]+r["generated"]["above"]==100
    assert thin(["s42","s41","s44","s47","s48"])==["s41","s44","s47"]
    assert len(tasks("trajectory"))==len(tasks("diversity"))==24
    assert len(tasks("intervention"))==6
    c=convergence(np.arange(30))
    assert c["30"]["prefix"]["mean"]==14.5


def test_translation_and_phase():
    n=8
    shape=(n,)*3
    q=np.zeros((*shape,5),dtype=np.float32)
    q[...,0]=1.
    q[...,1:4]=np.random.default_rng(4).normal(size=(*shape,3))
    q[...,4]=10.
    modes=phase_modes(shape)
    f=velocity_features(q,1.,modes)
    g=velocity_features(np.roll(q,(1,2,3),axis=(0,1,2)),1.,modes)
    direct,peak,shift=periodic_correlation(f["fft"],g["fft"],shape)
    np.testing.assert_allclose(peak,1.,atol=2e-6)
    assert shift==[1,2,3]
    assert abs(direct)<.2
    same,peak_same,_=periodic_correlation(f["fft"],f["fft"],shape)
    np.testing.assert_allclose([same,peak_same],1.,atol=2e-6)
    a=np.array([[1.,1.],[-1.,1.]],dtype=np.complex64)
    np.testing.assert_allclose(phase_matrix(a,a),np.eye(2),atol=1e-6)
    assert abs(phase_concentration(a)["mean"])<1e-6


def test_mean_intervention_preserves_fluctuations():
    x=torch.randn(512,5,generator=torch.Generator().manual_seed(42))
    target=torch.arange(5,dtype=torch.float64)
    y=impose_mean(x,target)
    torch.testing.assert_close(y.mean(0,dtype=torch.float64),target,rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(y-y.mean(0),x-x.mean(0),rtol=1e-5,atol=1e-6)

    class Model(torch.nn.Module):
        use_absolute_coordinate_embedding=False
        sparse_attention_backend="torch_sparse_triton"

        def forward(self,state,**kwargs):
            return state*2

    wrap=MeanVelocity(Model(),target)
    z=wrap(x)
    torch.testing.assert_close(z.mean(0,dtype=torch.float64),target,rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(z-z.mean(0),2*(x-x.mean(0)),rtol=1e-5,atol=2e-6)
