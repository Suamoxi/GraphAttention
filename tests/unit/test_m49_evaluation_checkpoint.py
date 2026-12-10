"""Evaluation accepts only the frozen model, epoch and topology."""
import pytest
import torch
from omegaconf import OmegaConf

from scripts.evaluate_m49_generation import validate_checkpoint, freeze_last_checkpoint


@pytest.mark.parametrize("model,policy,epoch", [
    ("FullDiTGraphTransformer","keep",75),
    ("FullDiTGraphTransformer","keep",80),
    ("AlternatingDilatedGeometricDiT","keep",1000),
    ("AlternatingDilatedGeometricDiT","periodic_quotient",1000),
    ("AlternatingDilatedGeometricDiT","drop_max",25),
])
def test_m49_valid_checkpoint(model,policy,epoch):
    cfg = OmegaConf.create({"model":{"_target_":"some.module."+model},
                            "data":{"periodic_endpoint_policy":policy}})
    ckpt = {"epoch":epoch-1,"global_step":epoch*50,"model_class":model}
    assert validate_checkpoint(ckpt,cfg,epoch) == (model,policy)
    with pytest.raises(ValueError,match="epoch/update"):
        validate_checkpoint(ckpt,cfg,epoch+1)
    with pytest.raises(ValueError,match="frozen source"):
        cfg.model._target_ = "some.module.Wrong"
        validate_checkpoint(ckpt,cfg,epoch)


def test_m49_full_rejects_unqualified_periodic_topology_and_sampling_study():
    cfg = OmegaConf.create({"model":{"_target_":"some.module.FullDiTGraphTransformer"},
                            "data":{"periodic_endpoint_policy":"periodic_quotient"}})
    ckpt = {"epoch":79,"global_step":4000,"model_class":"FullDiTGraphTransformer"}
    with pytest.raises(ValueError,match="original stored-node"):
        validate_checkpoint(ckpt,cfg,80)
    cfg.data.periodic_endpoint_policy = "keep"
    with pytest.raises(ValueError,match="sampling study"):
        validate_checkpoint(ckpt,cfg,80,sampling_study=True)


def test_freeze_last_publishes_only_exact_epoch_without_overwriting(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    cfg = OmegaConf.create({"model":{"_target_":"some.module.FullDiTGraphTransformer"},
                            "data":{"periodic_endpoint_policy":"keep"}})
    ckpt = {"epoch":119, "global_step":6000, "model_class":"FullDiTGraphTransformer",
            "model_state_dict":{"w":torch.tensor([1.])}}
    torch.save(ckpt, run / "last.pt")
    with pytest.raises(ValueError, match="epoch/update"):
        freeze_last_checkpoint(run, cfg, 121)
    assert not (run / "epoch_0121.pt").exists()
    frozen = freeze_last_checkpoint(run, cfg, 120)
    assert frozen.name == "epoch_0120.pt"
    assert frozen.read_bytes() == (run / "last.pt").read_bytes()
    ckpt["model_state_dict"]["w"] = torch.tensor([2.])
    torch.save(ckpt, run / "last.pt")
    assert freeze_last_checkpoint(run, cfg, 120) == frozen
    assert torch.equal(torch.load(frozen, weights_only=True)["model_state_dict"]["w"],
                       torch.tensor([1.]))


@pytest.mark.parametrize("multiscale", [False, True])
def test_m49_meshgraphnet_periodic_checkpoint(multiscale):
    geometry = {"attention_edge_indices": {}}
    if multiscale:
        geometry["x_meshgraphnet"] = {"levels": 3, "coarsening_factor": 2, "k": 6}
    cfg = OmegaConf.create({
        "model": {"_target_": "graph_attention.models.meshgraphnet.MeshGraphNet",
                  "multiscale": multiscale},
        "data": {"periodic_endpoint_policy": "periodic_quotient"},
        "geometry": geometry,
    })
    ckpt = {
        "epoch": 49, "global_step": 2500, "model_class": "MeshGraphNet",
        "initialization": {"architecture_family": "x_meshgraphnet" if multiscale else "meshgraphnet"},
        "runtime_provenance": {"git": {"sha": "abc", "dirty": False}},
    }
    assert validate_checkpoint(ckpt, cfg, 50) == ("MeshGraphNet", "periodic_quotient")
    with pytest.raises(ValueError, match="sampling study"):
        validate_checkpoint(ckpt, cfg, 50, sampling_study=True)
    cfg.data.periodic_endpoint_policy = "keep"
    with pytest.raises(ValueError, match="periodic quotient"):
        validate_checkpoint(ckpt, cfg, 50)
    cfg.data.periodic_endpoint_policy = "periodic_quotient"
    ckpt["runtime_provenance"]["git"]["sha"] = None
    with pytest.raises(ValueError, match="clean Git provenance"):
        validate_checkpoint(ckpt, cfg, 50)
    ckpt["runtime_provenance"]["git"]["sha"] = "abc"
    cfg.model.multiscale = not multiscale
    with pytest.raises(ValueError, match="architecture family mismatch"):
        validate_checkpoint(ckpt, cfg, 50)
