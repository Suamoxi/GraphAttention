"""Linear Gaussian flow-matching task for packed node fields."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterable
from dataclasses import replace
from operator import index as operator_index

import torch
from torch import nn

from graph_attention.geometry.relative import periodic_length_from_mesh_metadata

from ..objectives import SampleLossAggregate, sample_reduced_mse
from .regression import NodeRegressionBatch, NodeRegressionTask

_FLOW_TIME_NAME = "flow_time"


class FlowMatchingTask(NodeRegressionTask):
    """Unconditional straight-path flow matching in standardized state space.

    Physical field selection and optional nondimensionalization reuse the frozen
    ``NodeRegressionTask`` data preparation path. Statistical standardization is
    applied by the training layer before this task constructs the Gaussian path.
    """

    training_metric_name = "flow_velocity_mse"
    training_seed_name = "path_seed"

    def __init__(
        self,
        state_fields: Iterable[str],
        conditioning_parameters: Iterable[str] = (),
        physical_nondimensionalization: bool = False,
        validation_seed: int = 1234,
        time_embedding_scale: float = 1.0,
    ) -> None:
        if isinstance(state_fields, str):
            raise TypeError("state_fields must be an iterable of field names, not one string")
        fields = tuple(state_fields)
        super().__init__(
            input_fields=fields,
            target_fields=fields,
            conditioning_parameters=conditioning_parameters,
            physical_nondimensionalization=physical_nondimensionalization,
        )
        self.state_fields = self.input_fields
        self.validation_seed = _nonnegative_int(validation_seed, "validation_seed")
        self.time_embedding_scale = float(time_embedding_scale)
        if not torch.isfinite(torch.tensor(self.time_embedding_scale)):
            raise ValueError("time_embedding_scale must be finite")
        if self.time_embedding_scale <= 0.0:
            raise ValueError("time_embedding_scale must be positive")

    def make_training_problem(
        self,
        batch: NodeRegressionBatch,
        *,
        generator: torch.Generator | None = None,
    ) -> NodeRegressionBatch:
        """Sample one straight Gaussian-to-data path point per physical graph."""

        _validate_state_batch(batch)
        times = torch.rand(
            (batch.num_graphs,),
            device=batch.inputs.device,
            dtype=batch.inputs.dtype,
            generator=generator,
        )
        source = torch.randn(
            batch.inputs.shape,
            device=batch.inputs.device,
            dtype=batch.inputs.dtype,
            generator=generator,
        )
        return _flow_problem(
            batch,
            times,
            source,
            time_embedding_scale=self.time_embedding_scale,
        )

    def make_validation_problem(self, batch: NodeRegressionBatch) -> NodeRegressionBatch:
        """Construct deterministic path points keyed only by validation seed and sample ID."""

        _validate_state_batch(batch)
        times, source = _deterministic_validation_inputs(batch, self.validation_seed)
        return _flow_problem(
            batch,
            times,
            source,
            time_embedding_scale=self.time_embedding_scale,
        )

    def make_model_probe(self, problem: NodeRegressionBatch) -> NodeRegressionBatch:
        """Expose the model-facing batch for the common generative runner."""

        if not isinstance(problem, NodeRegressionBatch):
            raise TypeError("flow-matching problem must be a NodeRegressionBatch")
        return problem

    def training_loss(
        self,
        predictions: torch.Tensor,
        problem: NodeRegressionBatch,
    ) -> SampleLossAggregate:
        """Return equal-physical-sample velocity MSE for common training orchestration."""

        if not isinstance(problem, NodeRegressionBatch):
            raise TypeError("flow-matching problem must be a NodeRegressionBatch")
        if predictions.shape != problem.targets.shape:
            raise ValueError(
                "flow-matching predictions must match target velocity shape: "
                f"got {tuple(predictions.shape)}, expected {tuple(problem.targets.shape)}"
            )
        return sample_reduced_mse(
            predictions,
            problem.targets,
            problem.ptr,
            node_weights=problem.node_weights,
        )

    def training_summary_metadata(self) -> dict[str, object]:
        """Describe the unchanged M11 straight-path flow-matching formulation."""

        return {
            "task": "linear_gaussian_flow_matching",
            "prediction_type": "velocity",
            "training_time_distribution": "t ~ Uniform(0,1)",
            "time_conditioning": "scaled_scalar_time",
            "time_embedding_scale": self.time_embedding_scale,
            "path": "x_t=(1-t)*x_source+t*x_data",
            "target_velocity": "x_data-x_source",
            "generation": "task.sample_standardized",
        }

    def sampler_name(
        self,
        *,
        steps: int,
        method: str = "flow_ode",
        solver: str = "heun",
        final_denoise: bool = False,
    ) -> str:
        """Return a stable label for the common generation artifact path."""

        step_count = _positive_int(steps, "steps")
        method_name = str(method)
        solver_name = str(solver)
        if method_name not in {"flow_ode", "flow_sde"}:
            raise ValueError("flow matching generation requires flow_ode or flow_sde")
        if solver_name not in {"euler", "heun"}:
            raise ValueError("flow matching solver must be 'euler' or 'heun'")
        if final_denoise:
            raise ValueError("flow matching does not use a separate final_denoise step")
        return f"{method_name}_{solver_name}_steps{step_count}"

    @torch.no_grad()
    def sample_standardized(
        self,
        model: nn.Module,
        batch: NodeRegressionBatch,
        *,
        steps: int,
        method: str = "flow_ode",
        solver: str = "heun",
        sampling_eps: float = 0.0,
        final_denoise: bool = False,
        sampling_seed: int = 5678,
        sampling_keys: Iterable[str] | None = None,
        state_mask: torch.Tensor | None = None,
        initial_source_index: torch.Tensor | None = None,
        step_observer: Callable[[int, torch.Tensor], None] | None = None,
        sampling_kappa: float | None = None,
        initial_source: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Integrate the Flow Matching ODE or its Gaussian-source stochastic counterpart.

        For flow_sde, epsilon(t)=kappa*(1-t)^2 and the score is recovered
        from the velocity. The additive Brownian increment is integrated
        exactly in variance on each step and reused in the Heun corrector.
        The initial noise stream remains identical to flow_ode.


        The Boolean mask acts on the INITIAL Gaussian and every velocity.
        None preserves the exact historical M11 behavior and random draws.
        initial_source_index optionally copies the original sample-keyed draws
        between equivalent nodes at t=0 only. This diagnostic does not constrain
        the learned velocity. The observer reads accepted states, including t=0.
        An explicit initial_source is an optional unmasked ODE-only source
        in native node order, for externally paired Gaussian realizations.
        The default sample-keyed Gaussian path remains unchanged.
        """

        _validate_state_batch(batch)
        step_count = _positive_int(steps, "steps")
        method_name = str(method)
        solver_name = str(solver)
        if method_name not in {"flow_ode", "flow_sde"}:
            raise ValueError("flow matching generation requires flow_ode or flow_sde")
        if solver_name not in {"euler", "heun"}:
            raise ValueError("solver must be 'euler' or 'heun'")
        if method_name == "flow_sde":
            if sampling_kappa is None or not math.isfinite(float(sampling_kappa)) or float(sampling_kappa) < 0:
                raise ValueError("flow_sde requires finite nonnegative sampling_kappa")
            kappa = float(sampling_kappa)
            if state_mask is not None or initial_source_index is not None:
                raise ValueError("flow_sde is qualified only for the unmasked iid Gaussian source")
        else:
            if sampling_kappa is not None:
                raise ValueError("sampling_kappa is only supported by flow_sde")
            kappa = 0.0
        if float(sampling_eps) != 0.0:
            raise ValueError("flow matching sampling_eps must be exactly 0.0")
        if final_denoise:
            raise ValueError("flow matching does not use a separate final_denoise step")
        seed = _nonnegative_int(sampling_seed, "sampling_seed")
        keys = _sampling_keys(batch, sampling_keys)
        if state_mask is not None:
            if not isinstance(state_mask, torch.Tensor) or state_mask.dtype != torch.bool:
                raise TypeError("state_mask must be a Boolean torch.Tensor")
            if state_mask.device != batch.inputs.device:
                raise ValueError("state_mask must share the sampled state device")
            if state_mask.ndim != 2 or state_mask.shape[0] != batch.inputs.shape[0] or (
                state_mask.shape[1] not in (1, batch.inputs.shape[1])
            ):
                raise ValueError("state_mask must have shape [N,1] or [N,C]")

        if initial_source is None:
            state = _deterministic_sampling_source(batch, seed, keys)
        else:
            if method_name != "flow_ode" or state_mask is not None or initial_source_index is not None:
                raise ValueError("explicit initial_source requires unmasked flow_ode without tied nodes")
            if (not isinstance(initial_source, torch.Tensor)
                    or initial_source.shape != batch.inputs.shape
                    or initial_source.dtype != batch.inputs.dtype
                    or initial_source.device != batch.inputs.device
                    or not torch.isfinite(initial_source).all()):
                raise ValueError("initial_source must be a finite tensor matching the batch state")
            state = initial_source.detach().clone()
        if initial_source_index is not None:
            index = initial_source_index
            if (index.dtype != torch.long or index.device != state.device
                    or index.shape != (state.shape[0],)):
                raise ValueError("initial_source_index must be long [N] on the state device")
            if (int(index.min()) < 0 or int(index.max()) >= len(state)
                    or not torch.equal(batch.batch_index[index], batch.batch_index)
                    or not torch.equal(index[index], index)):
                raise ValueError("source representatives must be idempotent and within each graph")
            state = state.index_select(0, index)
        if state_mask is not None:
            state = state.masked_fill(~state_mask, 0.0)
        if step_observer is not None:
            step_observer(0, state)
        # Separate purpose from the historical initial-state stream; identical
        # Brownian draws across kappa at fixed step count and generated keys.
        if kappa > 0.0:
            counts = _node_counts(batch)
            generators = [_sample_generator(state.device, seed, "sampling_brownian", key)
                          for key in keys]
        dt = 1.0 / step_count
        for step in range(step_count):
            t_value = step / step_count
            times = torch.full(
                (batch.num_graphs,),
                t_value,
                dtype=state.dtype,
                device=state.device,
            )
            k1 = _model_velocity(
                model,
                batch,
                state,
                times,
                time_embedding_scale=self.time_embedding_scale,
            )
            noise = None
            if kappa > 0.0:
                k1 = _stochastic_drift(state, k1, t_value, kappa)
                # Var(int_t^(t+dt) sqrt(2*kappa)*(1-s) dW_s).
                variance = 2.0 * kappa * dt * ((1.0 - t_value - dt/2.0)**2 + dt**2/12.0)
                noise = math.sqrt(variance) * torch.cat([
                    torch.randn((n, state.shape[1]), device=state.device,
                                dtype=state.dtype, generator=rng)
                    for n, rng in zip(counts, generators, strict=True)
                ], dim=0)
            if state_mask is not None:
                k1 = k1.masked_fill(~state_mask, 0.0)
            if solver_name == "euler":
                state = state + dt * k1
                if noise is not None:
                    state = state + noise
                if step_observer is not None:
                    step_observer(step + 1, state)
                continue

            predictor = state + dt * k1
            if noise is not None:
                predictor = predictor + noise
            next_times = torch.full(
                (batch.num_graphs,),
                (step + 1) / step_count,
                dtype=state.dtype,
                device=state.device,
            )
            k2 = _model_velocity(
                model,
                batch,
                predictor,
                next_times,
                time_embedding_scale=self.time_embedding_scale,
            )
            if kappa > 0.0:
                k2 = _stochastic_drift(predictor, k2, (step + 1) / step_count, kappa)
            if state_mask is not None:
                k2 = k2.masked_fill(~state_mask, 0.0)
            state = state + 0.5 * dt * (k1 + k2)
            if noise is not None:
                state = state + noise
            if step_observer is not None:
                step_observer(step + 1, state)

        if not torch.isfinite(state).all():
            raise ValueError("flow-matching sampler produced NaN or Inf values")
        return state


def _stochastic_drift(state, velocity, t, kappa):
    # epsilon*score = kappa*(1-t)*(t*v-x), including the exact t=1 limit.
    return velocity + kappa * (1.0 - t) * (t * velocity - state)


def _flow_problem(
    batch: NodeRegressionBatch,
    times: torch.Tensor,
    source: torch.Tensor,
    *,
    time_embedding_scale: float,
) -> NodeRegressionBatch:
    if times.shape != (batch.num_graphs,) or not times.is_floating_point():
        raise ValueError(f"times must have floating shape [{batch.num_graphs}]")
    if times.dtype != batch.inputs.dtype or times.device != batch.inputs.device:
        raise TypeError("times must share batch input dtype and device")
    if source.shape != batch.inputs.shape:
        raise ValueError("Gaussian source must have the same shape as the data state")
    if source.dtype != batch.inputs.dtype or source.device != batch.inputs.device:
        raise TypeError("Gaussian source must share batch input dtype and device")

    node_times = times[batch.batch_index].unsqueeze(1)
    state = (1.0 - node_times) * source + node_times * batch.inputs
    velocity = batch.inputs - source
    conditioning = _time_conditioning(
        batch,
        times,
        time_embedding_scale=time_embedding_scale,
    )
    velocity_channels = tuple(f"d_dt:{name}" for name in batch.input_channels)
    return replace(
        batch,
        inputs=state,
        targets=velocity,
        conditioning=conditioning,
        conditioning_names=batch.conditioning_names + (_FLOW_TIME_NAME,),
        target_channels=velocity_channels,
    )


def _time_conditioning(
    batch: NodeRegressionBatch,
    times: torch.Tensor,
    *,
    time_embedding_scale: float,
) -> torch.Tensor:
    scaled_times = times * time_embedding_scale
    return torch.cat((batch.conditioning, scaled_times.unsqueeze(1)), dim=1)


def _deterministic_validation_inputs(
    batch: NodeRegressionBatch,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    times: list[torch.Tensor] = []
    sources: list[torch.Tensor] = []
    node_counts = _node_counts(batch)
    for node_count, sample_id in zip(node_counts, batch.source.sample_ids, strict=True):
        generator = _sample_generator(batch.inputs.device, seed, "validation", sample_id)
        times.append(
            torch.rand(
                (),
                device=batch.inputs.device,
                dtype=batch.inputs.dtype,
                generator=generator,
            )
        )
        sources.append(
            torch.randn(
                (node_count, batch.inputs.shape[1]),
                device=batch.inputs.device,
                dtype=batch.inputs.dtype,
                generator=generator,
            )
        )
    return torch.stack(times), torch.cat(sources, dim=0)


def _sampling_keys(
    batch: NodeRegressionBatch,
    sampling_keys: Iterable[str] | None,
) -> tuple[str, ...]:
    if sampling_keys is None:
        keys = tuple(batch.source.sample_ids)
    else:
        keys = tuple(sampling_keys)
    if len(keys) != batch.num_graphs:
        raise ValueError(
            "sampling_keys must contain exactly one key per graph: "
            f"got {len(keys)}, expected {batch.num_graphs}"
        )
    if any(not isinstance(value, str) or not value for value in keys):
        raise ValueError("sampling_keys must contain non-empty strings")
    return keys


def _deterministic_sampling_source(
    batch: NodeRegressionBatch,
    seed: int,
    sampling_keys: tuple[str, ...],
) -> torch.Tensor:
    sources: list[torch.Tensor] = []
    node_counts = _node_counts(batch)
    for node_count, sample_key in zip(node_counts, sampling_keys, strict=True):
        generator = _sample_generator(batch.inputs.device, seed, "sampling", sample_key)
        sources.append(
            torch.randn(
                (node_count, batch.inputs.shape[1]),
                device=batch.inputs.device,
                dtype=batch.inputs.dtype,
                generator=generator,
            )
        )
    return torch.cat(sources, dim=0)


def _node_counts(batch: NodeRegressionBatch) -> list[int]:
    counts = (batch.ptr[1:] - batch.ptr[:-1]).detach().cpu().tolist()
    return [int(value) for value in counts]


def _sample_generator(
    device: torch.device,
    seed: int,
    purpose: str,
    sample_id: str,
) -> torch.Generator:
    if not sample_id:
        raise ValueError("deterministic flow matching requires non-empty sample IDs")
    payload = f"{seed}\0{purpose}\0{sample_id}".encode()
    hashed = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")
    manual_seed = hashed % (2**63 - 1)
    return torch.Generator(device=device).manual_seed(manual_seed)


def _model_velocity(
    model: nn.Module,
    batch: NodeRegressionBatch,
    state: torch.Tensor,
    times: torch.Tensor,
    *,
    time_embedding_scale: float,
) -> torch.Tensor:
    conditioning = _time_conditioning(
        batch,
        times,
        time_embedding_scale=time_embedding_scale,
    )
    model_kwargs = {
        "edge_index": batch.edge_index,
        "coords": batch.coords,
        "batch_index": batch.batch_index,
        "conditioning": conditioning,
    }
    length = periodic_length_from_mesh_metadata(
        getattr(getattr(batch, "source", None), "mesh_metadata", ())
    )
    if any(m.get("periodic_endpoint_policy") == "periodic_quotient"
           for m in getattr(getattr(batch, "source", None), "mesh_metadata", ())):
        if getattr(model, "use_absolute_coordinate_embedding", None) is not False:
            raise ValueError("periodic quotient requires a relative-only DiNAT")
        if length is None:
            raise ValueError("missing nondimensional periodic box length")
        # Use the same segmented packed adaLN execution as generic training
        # for this new policy, without changing historical sampling.
        if getattr(model, "sparse_attention_backend", None) == "torch_sparse_triton":
            model_kwargs["graph_sizes"] = (
                (state.shape[0],) if batch.num_graphs == 1
                else tuple(int(n) for n in (batch.ptr[1:] - batch.ptr[:-1]).tolist())
            )
    if length is not None:
        model_kwargs["periodic_length"] = length
    if batch.attention_edge_indices:
        model_kwargs["attention_edge_indices"] = batch.attention_edge_indices
    velocity = model(state, **model_kwargs)
    if velocity.shape != state.shape:
        raise ValueError(
            "flow-matching model output must match the state shape: "
            f"got {tuple(velocity.shape)}, expected {tuple(state.shape)}"
        )
    return velocity


def _validate_state_batch(batch: NodeRegressionBatch) -> None:
    if _FLOW_TIME_NAME in batch.conditioning_names:
        raise ValueError("base conditioning must not already define the reserved flow_time name")
    if batch.input_channels != batch.target_channels:
        raise ValueError("flow matching requires identical ordered input and target state channels")
    if batch.inputs.shape != batch.targets.shape:
        raise ValueError("flow matching requires identical input and target state shapes")
    if batch.conditioning.ndim != 2 or batch.conditioning.shape[0] != batch.num_graphs:
        raise ValueError("base conditioning must have shape [B, C]")


def _positive_int(value: int, name: str) -> int:
    count = _integer(value, name)
    if count <= 0:
        raise ValueError(f"{name} must be positive")
    return count


def _nonnegative_int(value: int, name: str) -> int:
    count = _integer(value, name)
    if count < 0:
        raise ValueError(f"{name} must be non-negative")
    return count


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    try:
        return operator_index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
