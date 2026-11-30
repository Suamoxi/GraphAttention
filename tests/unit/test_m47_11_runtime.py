"""CPU checks for benchmark-local geometry reuse and numerical audit gates."""
from dataclasses import dataclass
from types import SimpleNamespace
import pytest
import torch

from scripts.benchmark_m47_11 import DeviceGeometryCache, CSRBank, compare_audit


@dataclass(frozen=True)
class Source:
    edge_index: torch.Tensor
    batch_index: torch.Tensor
    ptr: torch.Tensor
    node_weights: torch.Tensor | None
    sample_ids: tuple[str, ...]


@dataclass(frozen=True)
class Batch:
    source: Source
    coords: torch.Tensor
    inputs: torch.Tensor
    targets: torch.Tensor
    conditioning: torch.Tensor
    attention_edge_indices: dict
    num_graphs: int = 1

    @property
    def edge_index(self):
        return self.source.edge_index

    @property
    def batch_index(self):
        return self.source.batch_index

    @property
    def ptr(self):
        return self.source.ptr

    @property
    def node_weights(self):
        return self.source.node_weights


def batch(sid, value):
    edges = torch.tensor([[0, 1], [1, 0]])
    source = Source(edges, torch.zeros(2,dtype=torch.long), torch.tensor([0,2]),
                    torch.ones(2), (sid,))
    return Batch(source, torch.zeros(2,3), torch.full((2,5),float(value)),
                 torch.full((2,5),float(value)), torch.full((1,2),float(value)),
                 {"dilated": edges.clone()})


def test_device_cache_reuses_only_static_tensors():
    cache = DeviceGeometryCache()
    mesh = object()
    device = torch.device("cpu")
    first, hit1 = cache.move(batch("first",1), mesh,"a",device)
    second, hit2 = cache.move(batch("second",2), mesh,"a",device)
    assert not hit1 and hit2
    assert second.edge_index is first.edge_index
    assert second.attention_edge_indices["dilated"] is first.attention_edge_indices["dilated"]
    assert second.coords is first.coords
    assert second.source.sample_ids == ("second",)
    assert torch.all(second.inputs == 2) and torch.all(second.targets == 2)
    assert torch.all(second.conditioning == 2)
    assert cache.move(batch("third",3),mesh,"b",device)[1] is False
    assert cache.move(batch("fourth",4),object(),"a",device)[1] is False


def test_csr_bank_does_not_mix_mesh_entries():
    bank = CSRBank()
    model = SimpleNamespace(_torch_sparse_topology_cache={})
    bank.select(model,"A")
    model._torch_sparse_topology_cache["local"] = "A_CSR"
    bank.select(model,"B")
    assert model._torch_sparse_topology_cache == {}
    model._torch_sparse_topology_cache["local"] = "B_CSR"
    bank.select(model,"A")
    assert model._torch_sparse_topology_cache["local"] == "A_CSR"


def test_full_tensor_parity_gate():
    reference = {"gradients": {"p": torch.ones(3)}, "parameters": {"p": torch.ones(3)}}
    assert all(v["violations"] == 0 for v in compare_audit(reference,reference).values())
    modified = {**reference, "parameters": {"p": torch.tensor([1.,1.,1.1])}}
    assert compare_audit(reference,modified)["parameters"]["violations"] == 1
    with pytest.raises(ValueError,match="invalid audit tensor"):
        compare_audit(reference,{**reference,"gradients":{"p":torch.full((3,),float("nan"))}})
