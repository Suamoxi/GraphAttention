"""Matched 9-layer DiNAT with a middle periodic global attention block."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from graph_attention.geometry import build_attention_edge_indices
from graph_attention.geometry.two_scale_hit import periodic_cartesian_edges
from graph_attention.models import periodic_full_dit
from graph_attention.models.dinat_dit import AlternatingDilatedGeometricDiT, DiNATDiTMultiheadAttention
from graph_attention.training.model_factory import instantiate_controlled_model

SCHEDULE = (1,2,1,2,1,1,2,1,2)


def config():
    return OmegaConf.create(dict(_target_="graph_attention.models.dinat_dit.AlternatingDilatedGeometricDiT",
        hidden_dim=128,num_heads=4,num_layers=9,mlp_ratio=4,condition_embed_dim=128,
        attention_hop_schedule=list(SCHEDULE),use_absolute_coordinate_embedding=False,
        sparse_attention_backend="scatter"))


def model_pair():
    cfg = config()
    probe = SimpleNamespace(inputs=torch.zeros(64,5),targets=torch.zeros(64,5),
                            coords=torch.zeros(64,3),conditioning=torch.zeros(1,1))
    control,_ = instantiate_controlled_model(cfg,probe,seed=42)
    cfg.full_attention_layers = [5]
    hybrid,meta = instantiate_controlled_model(cfg,probe,seed=42)
    assert meta["full_attention_layers"] == [5]
    assert meta["layer_topology_schedule"] == [1,2,1,2,"full",1,2,1,2]
    assert set(hybrid.state_dict()) == set(control.state_dict())
    for name,p in control.state_dict().items():
        torch.testing.assert_close(p,hybrid.state_dict()[name],rtol=0,atol=0)
    return hybrid,control


def test_matched_weights_and_layer_types():
    hybrid,_ = model_pair()
    for i,block in enumerate(hybrid.blocks):
        assert isinstance(block.attention, periodic_full_dit.PeriodicFullDiTAttention
                          if i==4 else DiNATDiTMultiheadAttention)
    for indices in ([0],[10],[5,5],[True]):
        with pytest.raises(ValueError,match="one-based"):
            AlternatingDilatedGeometricDiT(5,5,128,4,9,3,
                use_absolute_coordinate_embedding=False,full_attention_layers=indices)
    with pytest.raises(ValueError,match="relative-only"):
        AlternatingDilatedGeometricDiT(5,5,128,4,9,3,full_attention_layers=[5])


def activate(model):
    with torch.no_grad():
        model.final_layer.projection.weight.normal_(std=.03)
        for block in model.blocks:
            block.adaLN_modulation[-1].weight.normal_(std=.03)
            block.adaLN_modulation[-1].bias.normal_(std=.03)


def graph(side, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    n=side**3
    axis=torch.arange(side,device=device,dtype=torch.float32)
    coords=torch.cartesian_prod(axis,axis,axis)*(4./side)
    edge=periodic_cartesian_edges(side).to(device)
    perm=torch.randperm(n,device=device,generator=generator)
    inverse=torch.argsort(perm)
    edge=inverse[edge]
    top=build_attention_edge_indices(edge.cpu(),n,{"dilated":"exact_two_hop"})
    return torch.randn(n,5,device=device,generator=generator), dict(
        coords=coords[perm],edge_index=edge,
        attention_edge_indices={k:v.to(device) for k,v in top.items()},
        conditioning=torch.tensor([[seed*.1]],device=device),periodic_length=4.)


def pack(a,b):
    x,ka=a
    y,kb=b
    n,m=len(x),len(y)
    return torch.cat((x,y)),dict(coords=torch.cat((ka["coords"],kb["coords"])),
        edge_index=torch.cat((ka["edge_index"],kb["edge_index"]+n),1),
        attention_edge_indices={k:torch.cat((v,kb["attention_edge_indices"][k]+n),1)
                                for k,v in ka["attention_edge_indices"].items()},
        batch_index=torch.repeat_interleave(torch.arange(2,device=x.device),
                                            torch.tensor([n,m],device=x.device)),
        graph_sizes=(n,m),conditioning=torch.cat((ka["conditioning"],kb["conditioning"])),
        periodic_length=4.)


def tiled_reference(q,k,v,table,lattice,side,scale,*,ordering=None):
    return periodic_full_dit.relative_attention_tiled(q,k,v,table,lattice,side,scale,32)


@pytest.mark.parametrize("checkpointing",[False,True])
def test_cpu_hybrid_dispatch_packing_and_gradients(monkeypatch,checkpointing):
    # The CPU uses the exact tiled reference only inside the global block.
    monkeypatch.setattr(periodic_full_dit,"relative_attention_flex",tiled_reference)
    model,_=model_pair()
    activate(model)
    model.activation_checkpointing=checkpointing
    a,b=graph(4,"cpu",17),graph(5,"cpu",18)
    x,kw=pack(a,b)
    model.eval()
    with torch.no_grad():
        expected=torch.cat((model(a[0],**a[1]),model(b[0],**b[1])))
        output=model(x,**kw)
        assert output.abs().max()>1e-5
        torch.testing.assert_close(output,expected,rtol=1e-5,atol=2e-5)
        perm=torch.cat((torch.randperm(len(a[0])),torch.randperm(len(b[0]))+len(a[0])))
        inverse=torch.argsort(perm)
        permuted=dict(kw,coords=kw["coords"][perm],edge_index=inverse[kw["edge_index"]],
                      attention_edge_indices={k:inverse[v] for k,v in kw["attention_edge_indices"].items()})
        torch.testing.assert_close(model(x[perm],**permuted)[inverse],output,rtol=1e-5,atol=2e-5)
        coords=a[1]["coords"].round().long()
        ids=(coords[:,0]*4+coords[:,1])*4+coords[:,2]
        shifted=(coords+torch.tensor([1,2,3]))%4
        sid=(shifted[:,0]*4+shifted[:,1])*4+shifted[:,2]
        p=torch.argsort(ids)[sid]
        torch.testing.assert_close(model(a[0][p],**a[1]),expected[:len(p)][p],rtol=1e-5,atol=2e-5)
    model.train()
    model(x.requires_grad_(),**kw).square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is None for p in model.coordinate_projection.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    for block in model.blocks:
        assert any(p.grad is not None and p.grad.abs().max()>0
                   for p in block.attention.geometry_mlp.parameters())
    with pytest.raises(ValueError,match="periodic length"):
        model(x,**dict(kw,periodic_length=None))


@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires actual target CUDA FlexAttention")
def test_cuda_hybrid_matches_tiled(monkeypatch):
    model,_=model_pair()
    activate(model)
    model=model.cuda().train()
    ref=deepcopy(model)
    x,kw=pack(graph(4,"cuda",17),graph(4,"cuda",18))
    old=torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        x=x.requires_grad_()
        y=model(x,**kw)
        y.square().mean().backward()
        actual=x.grad.detach().clone()
        monkeypatch.setattr(periodic_full_dit,"relative_attention_flex",tiled_reference)
        xr=x.detach().clone().requires_grad_()
        yr=ref(xr,**kw)
        yr.square().mean().backward()
        torch.testing.assert_close(y,yr,rtol=3e-3,atol=3e-4)
        torch.testing.assert_close(actual,xr.grad,rtol=3e-3,atol=3e-4)
        reference=dict(ref.named_parameters())
        for name,p in model.named_parameters():
            rp=reference[name]
            if rp.grad is None:
                assert p.grad is None
            else:
                assert p.grad is not None and torch.isfinite(p.grad).all()
                torch.testing.assert_close(p.grad,rp.grad,rtol=3e-3,atol=3e-4)
        assert any(p.grad.abs().max()>0 for p in model.blocks[4].attention.geometry_mlp.parameters())
    finally:
        torch.set_float32_matmul_precision(old)
