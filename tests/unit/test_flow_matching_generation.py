from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from graph_attention.data import SyntheticMeshDataset
from graph_attention.tasks import FlowMatchingTask
from graph_attention.training import ChannelStandardizer, TaskStandardizers
from scripts.generate_generative import (
    _generate_test_population,
    _model_evaluations,
    _sampling_settings,
)


class _ZeroVelocity(torch.nn.Module):
    def forward(
        self,
        inputs: torch.Tensor,
        *,
        edge_index: torch.Tensor,
        coords: torch.Tensor,
        batch_index: torch.Tensor,
        conditioning: torch.Tensor,
        attention_edge_indices: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        del edge_index, coords, batch_index, conditioning, attention_edge_indices
        return torch.zeros_like(inputs)


def _batch():
    dataset = SyntheticMeshDataset(num_samples=2, spatial_dim=2, seed=7)
    task = FlowMatchingTask(state_fields=("rho", "momentum"), validation_seed=91)
    batch = task.pack_and_prepare([dataset[0], dataset[1]], dataset.field_catalog)
    return task, batch


def _identity_standardizers(channel_names: tuple[str, ...]) -> TaskStandardizers:
    mean = torch.zeros(len(channel_names), dtype=torch.float32)
    scale = torch.ones(len(channel_names), dtype=torch.float32)
    return TaskStandardizers(
        inputs=ChannelStandardizer(channel_names=channel_names, mean=mean, scale=scale),
        targets=ChannelStandardizer(
            channel_names=channel_names,
            mean=mean.clone(),
            scale=scale.clone(),
        ),
        train_sample_ids=("synthetic_train",),
        physical_nondimensionalization=False,
        weighting="sample_balanced",
    )


def test_flow_ode_sampling_settings_and_nfe() -> None:
    settings = _sampling_settings(
        OmegaConf.create(
            {
                "steps": 50,
                "method": "flow_ode",
                "solver": "heun",
                "sampling_eps": 0.0,
                "final_denoise": False,
                "seed": 5678,
            }
        )
    )
    assert settings["sampling_eps"] == 0.0
    assert settings["final_denoise"] is False
    assert _model_evaluations(
        steps=50,
        method="flow_ode",
        solver="heun",
        final_denoise=False,
    ) == 100

    with pytest.raises(ValueError, match="sampling_eps must be 0 for flow_ode"):
        _sampling_settings(
            OmegaConf.create(
                {
                    "steps": 50,
                    "method": "flow_ode",
                    "solver": "heun",
                    "sampling_eps": 1.0e-3,
                    "final_denoise": False,
                    "seed": 5678,
                }
            )
        )


def test_flow_task_exposes_generic_sampler_contract() -> None:
    task, batch = _batch()
    assert (
        task.sampler_name(
            steps=50,
            method="flow_ode",
            solver="heun",
            final_denoise=False,
        )
        == "flow_ode_heun_steps50"
    )

    first = task.sample_standardized(
        _ZeroVelocity(),
        batch,
        steps=2,
        method="flow_ode",
        solver="heun",
        sampling_eps=0.0,
        final_denoise=False,
        sampling_seed=44,
        sampling_keys=("gen_000000", "gen_000001"),
    )
    repeated = task.sample_standardized(
        _ZeroVelocity(),
        batch,
        steps=2,
        method="flow_ode",
        solver="heun",
        sampling_eps=0.0,
        final_denoise=False,
        sampling_seed=44,
        sampling_keys=("gen_000000", "gen_000001"),
    )
    torch.testing.assert_close(first, repeated, rtol=0.0, atol=0.0)

    changed_keys = task.sample_standardized(
        _ZeroVelocity(),
        batch,
        steps=2,
        method="flow_ode",
        solver="heun",
        sampling_eps=0.0,
        final_denoise=False,
        sampling_seed=44,
        sampling_keys=("gen_100000", "gen_100001"),
    )
    assert not torch.equal(first, changed_keys)


def test_generic_population_generation_supports_flow_matching() -> None:
    task, batch = _batch()
    standardizers = _identity_standardizers(batch.input_channels)
    sampling = {
        "steps": 2,
        "method": "flow_ode",
        "solver": "heun",
        "sampling_eps": 0.0,
        "final_denoise": False,
        "seed": 44,
    }
    sampler = task.sampler_name(
        steps=2,
        method="flow_ode",
        solver="heun",
        final_denoise=False,
    )

    artifact, generation = _generate_test_population(
        _ZeroVelocity(),
        [batch],
        task=task,
        standardizers=standardizers,
        device=torch.device("cpu"),
        sampling=sampling,
        sampler=sampler,
    )

    assert artifact["generated_ids"] == ("gen_000000", "gen_000001")
    assert artifact["reference_ids"] == batch.source.sample_ids
    assert artifact["generated_reference_pairing"] is False
    assert artifact["generated_nondimensional"].shape == batch.inputs.shape
    assert artifact["target_nondimensional"].shape == batch.inputs.shape
    assert artifact["model_evaluations"] == 4
    assert generation["model_evaluations"] == 4
    assert generation["initial_state_distribution"] == "standard_normal_at_t0"
    assert generation["reference_pairing"] is False


def test_flow_sde_zero_kappa_matches_ode_exactly():
    task, batch = _batch()
    model = _ZeroVelocity()
    kwargs = dict(steps=5, solver="heun", sampling_seed=44,
                  sampling_keys=("gen_000000", "gen_000001"))
    ode = task.sample_standardized(model, batch, **kwargs)
    sde = task.sample_standardized(model, batch, **kwargs,
                                  method="flow_sde", sampling_kappa=0.)
    torch.testing.assert_close(ode, sde, rtol=0., atol=0.)
    for invalid in (-1., float("nan"), float("inf"), None):
        with pytest.raises(ValueError, match="sampling_kappa"):
            task.sample_standardized(model, batch, **kwargs,
                                     method="flow_sde", sampling_kappa=invalid)


def test_flow_sde_keyed_brownian_is_independent_of_batching():
    dataset = SyntheticMeshDataset(num_samples=2, spatial_dim=2, seed=7)
    task, batch = _batch()
    model = _ZeroVelocity()
    kwargs = dict(steps=4, method="flow_sde", solver="heun",
                  sampling_kappa=.5, sampling_seed=44)
    keys = ("gen_000000", "gen_000001")
    states = []
    packed = task.sample_standardized(model, batch, **kwargs, sampling_keys=keys,
                                     step_observer=lambda i, x: states.append(x.clone()))
    repeated = task.sample_standardized(model, batch, **kwargs, sampling_keys=keys)
    torch.testing.assert_close(packed, repeated, rtol=0., atol=0.)
    separate = []
    for i, key in enumerate(keys):
        single = task.pack_and_prepare([dataset[i]], dataset.field_catalog)
        separate.append(task.sample_standardized(model, single, **kwargs, sampling_keys=(key,)))
    torch.testing.assert_close(packed, torch.cat(separate), rtol=0., atol=0.)
    initial = task.sample_standardized(model, batch, steps=4, sampling_seed=44,
                                       sampling_keys=keys)
    torch.testing.assert_close(states[0], initial, rtol=0., atol=0.)
    assert not torch.equal(initial, packed)
    assert len(states) == 5


def test_flow_sde_exact_gaussian_velocity_recovers_probability_path():
    # Independent Gaussian modes with strongly different target variances.
    # This qualifies the score sign, time dependence, diffusion strength and
    # reuse of the same noise in predictor and corrector, not CFD accuracy.
    dataset = SyntheticMeshDataset(num_samples=1, min_nodes=16384, max_nodes=16384,
                                   spatial_dim=2, seed=7)
    task = FlowMatchingTask(state_fields=("rho", "momentum"))
    batch = task.pack_and_prepare([dataset[0]], dataset.field_catalog)
    target_var = torch.tensor([.1, 1., 5.])
    class GaussianVelocity(torch.nn.Module):
        def forward(self, inputs, *, conditioning, batch_index, **kwargs):
            t = conditioning[batch_index, -1:]
            a = (t*target_var-(1-t))/((1-t)**2+t*t*target_var)
            return a*inputs
    def observe(step, state):
        if step in (0, 10, 25, 40, 50):
            t = step/50
            exact = (1-t)**2+t*t*target_var
            torch.testing.assert_close(state.var(0, unbiased=False), exact,
                                       rtol=.06, atol=.003)
    task.sample_standardized(GaussianVelocity(), batch, steps=50,
                             method="flow_sde", solver="heun", sampling_kappa=1.,
                             sampling_seed=5678, step_observer=observe)


def test_generic_flow_sde_metadata_and_model_evaluations():
    task, batch = _batch()
    settings = _sampling_settings(OmegaConf.create(dict(
        steps=2, method="flow_sde", solver="heun", sampling_eps=0.,
        final_denoise=False, seed=44, kappa=.5)))
    artifact, generation = _generate_test_population(
        _ZeroVelocity(), [batch], task=task,
        standardizers=_identity_standardizers(batch.input_channels),
        device=torch.device("cpu"), sampling=settings,
        sampler=task.sampler_name(steps=2, method="flow_sde", solver="heun"))
    assert artifact["sampling_method"] == "flow_sde"
    assert artifact["sampling_kappa"] == generation["sampling_kappa"] == .5
    assert generation["initial_state_distribution"] == "standard_normal_at_t0"
    assert artifact["model_evaluations"] == generation["model_evaluations"] == 4
    assert generation["reference_pairing"] is False
