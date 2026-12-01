from types import SimpleNamespace
import pytest
import torch
from graph_attention.tasks.mean_projection import SpatialMeanProjection, projected_heun
from scripts.m51_common import prior_indices


def batch(weights=None):
    x = torch.arange(20,dtype=torch.float32).reshape(10,2)/4
    return SimpleNamespace(inputs=x,ptr=torch.tensor([0,2,10]),
        batch_index=torch.tensor([0]*2+[1]*8),num_graphs=2,node_weights=weights,
        source=SimpleNamespace(mesh_metadata=(
            {"periodic_endpoint_policy":"periodic_quotient","unique_grid_shape":(2,1,1)},
            {"periodic_endpoint_policy":"periodic_quotient","unique_grid_shape":(2,2,2)})))


def test_weighted_projection_and_gradient():
    b = batch(torch.arange(1,11,dtype=torch.float32))
    p = SpatialMeanProjection(b)
    x = b.inputs.clone().requires_grad_()
    y = p.center(x)
    torch.testing.assert_close(p.means(y),torch.zeros(2,2),atol=5e-7,rtol=0)
    y.square().sum().backward()
    assert torch.isfinite(x.grad).all()
    prescribed = torch.tensor([[2.,3.],[-1.,4.]])
    torch.testing.assert_close(p.means(p.with_mean(x,prescribed)),prescribed,atol=5e-7,rtol=0)


def test_no_implicit_weights_on_unknown_mesh():
    b = batch()
    b.source.mesh_metadata = ({},{})
    with pytest.raises(ValueError,match="physical node weights"):
        SpatialMeanProjection(b)


def test_prior_independent_of_batch_order():
    keys = ("gen_000001","gen_000002","gen_000003")
    a = prior_indices(keys,800)
    assert a.tolist() == prior_indices(keys[::-1],800)[::-1].tolist()
    assert all(0 <= i < 800 for i in a)


def test_projected_heun_enforces_predictor_and_accepted_means(monkeypatch):
    b = batch()
    p = SpatialMeanProjection(b)
    x = b.inputs
    m0 = p.means(x)
    m1 = torch.tensor([[0.5,-1.],[2.,1.]])
    def velocity(model,batch,state,times,**kwargs):
        t = float(times[0])
        torch.testing.assert_close(p.means(state),(1-t)*m0+t*m1,atol=2e-6,rtol=0)
        return torch.ones_like(state)*100.
    monkeypatch.setattr("graph_attention.tasks.mean_projection._model_velocity",velocity)
    seen = []
    def observe(step,state):
        seen.append(step)
        t = step/5
        torch.testing.assert_close(p.means(state),(1-t)*m0+t*m1,atol=2e-6,rtol=0)
    y = projected_heun(SimpleNamespace(time_embedding_scale=1.),None,b,x,m0,m1,
                       steps=5,projection=p,step_observer=observe)
    torch.testing.assert_close(p.center(y),p.center(x),atol=2e-6,rtol=0)
    assert seen == list(range(6))
