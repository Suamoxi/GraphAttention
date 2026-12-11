"""Scientific and interface tests for the mesh-native X-MGN baseline."""
from dataclasses import replace

import pytest
import torch
from omegaconf import OmegaConf

from graph_attention.data.contracts import FieldCatalog, FieldSpec, FieldRole, FieldSupport, Mesh, Sample
from graph_attention.geometry.relative import edge_relative_displacement
from graph_attention.geometry.x_meshgraphnet import build_xmgn_edge_index
from graph_attention.models.meshgraphnet import MeshGraphNet
from graph_attention.tasks import FlowMatchingTask
from graph_attention.training.data_pipeline import GraphTaskCollator
from graph_attention.training.model_factory import instantiate_controlled_model


def grid(side=8):
    a = torch.arange(side)
    coords = torch.cartesian_prod(a, a, a).float()
    ids = torch.arange(side**3).reshape((side,) * 3)
    source = ids.flatten().repeat(6)
    target = torch.cat([ids.roll(s, d).flatten() for d in range(3) for s in (-1, 1)])
    return coords, torch.stack((source, target))


def test_multiscale_geometry_periodic_and_permutation():
    pytest.importorskip("scipy")
    coords, local = grid()
    n = len(coords)
    edges = build_xmgn_edge_index(coords, local, periodic_length=8.)
    keys = edges[1] * n + edges[0]
    assert torch.isin(local[1] * n + local[0], keys).all()
    assert len(keys) == len(keys.unique())
    assert not (edges[0] == edges[1]).any()
    assert edge_relative_displacement(coords, edges, periodic_length=8.).norm(dim=1).max() > 1
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(7))
    inv = torch.argsort(perm)
    shuffled = build_xmgn_edge_index(coords[perm], inv[local], periodic_length=8.)
    restored = perm[shuffled]
    assert torch.equal((restored[1] * n + restored[0]).sort().values, keys)


def test_periodic_forward_and_backward():
    coords, local = grid(4)
    torch.manual_seed(4)
    model = MeshGraphNet(5, 5, hidden_dim=16, num_layers=2,
                         multiscale=False, activation_checkpointing=True)
    # A nonzero output head is required for a meaningful equivariance test.
    torch.nn.init.normal_(model.decoder[-1].weight, std=0.1)
    x = torch.randn(len(coords), 5, requires_grad=True)
    condition = torch.tensor([[500.]])
    kwargs = dict(edge_index=local, conditioning=condition, periodic_length=4.)
    y = model(x, coords=coords, **kwargs)
    shifted = (coords + torch.tensor([1., 2., 3.])).remainder(4.)
    torch.testing.assert_close(y, model(x, coords=shifted, **kwargs))
    y.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_packed_flow_matching_factory_and_sampling():
    pytest.importorskip("scipy")
    coords, local = grid(4)
    mesh = Mesh(coords=coords, edge_index=local)
    catalog = FieldCatalog((FieldSpec("rho", FieldSupport.NODE, FieldRole.PRIMARY_STATE),))
    task = FlowMatchingTask(("rho",), time_embedding_scale=1000.)
    collator = GraphTaskCollator(task, catalog, {
        "attention_edge_indices": {},
        "x_meshgraphnet": {"levels": 2, "k": 3},
    })
    sample = Sample(sample_id="a", mesh=mesh, fields={"rho": torch.randn(len(coords), 1)})
    batch = collator([sample, replace(sample, sample_id="b")])
    edges = batch.attention_edge_indices["xmgn"]
    assert torch.equal(batch.batch_index[edges[0]], batch.batch_index[edges[1]])
    assert len(collator._attention_topology_cache) == 1
    problem = task.make_training_problem(batch, generator=torch.Generator().manual_seed(1))
    cfg = OmegaConf.create({
        "_target_": "graph_attention.models.meshgraphnet.MeshGraphNet",
        "hidden_dim": 16, "num_layers": 2, "multiscale": True,
    })
    model, metadata = instantiate_controlled_model(cfg, problem, seed=3)
    assert metadata["architecture_family"] == "x_meshgraphnet"
    kwargs = dict(coords=problem.coords, edge_index=problem.edge_index,
                  batch_index=problem.batch_index, conditioning=problem.conditioning,
                  attention_edge_indices=problem.attention_edge_indices)
    out = model(problem.inputs, **kwargs)
    assert out.shape == problem.targets.shape
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    (out - problem.targets).square().mean().backward()
    optimizer.step()
    with torch.no_grad():
        generated = task.sample_standardized(model.eval(), batch, steps=2, solver="heun")
    assert generated.shape == batch.inputs.shape
    assert torch.isfinite(generated).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_training_smoke():
    coords, local = grid(4)
    model = MeshGraphNet(5, 5, hidden_dim=16, num_layers=2, multiscale=False).cuda()
    output = model(torch.randn(len(coords), 5, device="cuda"), coords=coords.cuda(),
                   edge_index=local.cuda(), conditioning=torch.ones(1, 1, device="cuda"),
                   periodic_length=4.)
    output.square().mean().backward()
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("width,expected", [(128, 1_242_245), (200, 3_006_605)])
def test_meshgraphnet_parameter_budget_and_topology_only_control(width, expected):
    common = dict(in_channels=5, out_channels=5, hidden_dim=width, num_layers=10,
                  spatial_dim=3, conditioning_channels=1, condition_embed_dim=128)
    torch.manual_seed(42)
    local = MeshGraphNet(**common, multiscale=False)
    torch.manual_seed(42)
    multiscale = MeshGraphNet(**common, multiscale=True)
    assert sum(p.numel() for p in local.parameters()) == expected
    assert sum(p.numel() for p in multiscale.parameters()) == expected
    assert local.state_dict().keys() == multiscale.state_dict().keys()
    assert all(torch.equal(value, multiscale.state_dict()[key])
               for key, value in local.state_dict().items())
