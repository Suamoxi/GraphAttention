"""M51 controlled alternatives to the linear Gaussian Flow Matching task."""
from __future__ import annotations

import math
from dataclasses import replace

import torch

from .flow_matching import (
    FlowMatchingTask, _deterministic_validation_inputs, _deterministic_sampling_source,
    _flow_problem, _sampling_keys, _time_conditioning, _validate_state_batch,
)
from .mean_projection import SpatialMeanProjection, projected_heun


class _PrescribedPathTask(FlowMatchingTask):
    """Keep the original graphwise time/noise draw order for matched experiments."""

    def make_training_problem(self,batch,*,generator=None):
        _validate_state_batch(batch)
        times = torch.rand((batch.num_graphs,),device=batch.inputs.device,
                           dtype=batch.inputs.dtype,generator=generator)
        source = torch.randn(batch.inputs.shape,device=batch.inputs.device,
                             dtype=batch.inputs.dtype,generator=generator)
        return self.prescribed_problem(batch,times,source)

    def make_validation_problem(self,batch):
        _validate_state_batch(batch)
        times,source = _deterministic_validation_inputs(batch,self.validation_seed)
        return self.prescribed_problem(batch,times,source)

    def effective_velocity(self,predicted,problem):
        return predicted

    def sampler_name(self,*,steps,method="flow_ode",solver="heun",final_denoise=False):
        if method != "flow_ode":
            raise ValueError("M51 variants are qualified only for deterministic ODE generation")
        return super().sampler_name(steps=steps,method=method,solver=solver,final_denoise=final_denoise)


class TrigonometricFlowMatchingTask(_PrescribedPathTask):
    """Independent Gaussian-to-data trig path; same NN and MSE as M49."""

    def prescribed_problem(self,batch,times,source):
        _validate_state_batch(batch)
        if (times.shape != (batch.num_graphs,) or times.dtype != batch.inputs.dtype
                or times.device != batch.inputs.device or source.shape != batch.inputs.shape
                or source.dtype != batch.inputs.dtype or source.device != batch.inputs.device):
            raise ValueError("invalid prescribed time/source contract")
        t = times[batch.batch_index].unsqueeze(1)
        alpha = torch.cos((math.pi/2)*t)
        beta = torch.sin((math.pi/2)*t)
        # Exact endpoints despite the FP32 representation of pi/2.
        alpha = torch.where(t==1,torch.zeros_like(alpha),alpha)
        beta = torch.where(t==1,torch.ones_like(beta),beta)
        state = alpha*source + beta*batch.inputs
        velocity = (math.pi/2)*(-beta*source+alpha*batch.inputs)
        return replace(batch,inputs=state,targets=velocity,
            conditioning=_time_conditioning(batch,times,time_embedding_scale=self.time_embedding_scale),
            conditioning_names=batch.conditioning_names+("flow_time",),
            target_channels=tuple(f"d_dt:{name}" for name in batch.input_channels))

    def sample_standardized(self,model,batch,*,method="flow_ode",**kwargs):
        if method != "flow_ode":
            raise ValueError("linear-path score recovery is invalid for this trigonometric path")
        return super().sample_standardized(model,batch,method=method,**kwargs)

    def training_summary_metadata(self):
        return dict(super().training_summary_metadata(),
            task="trigonometric_gaussian_flow_matching",
            path="x_t=cos(pi*t/2)*x_source+sin(pi*t/2)*x_data",
            target_velocity="(pi/2)*(-sin(pi*t/2)*x_source+cos(pi*t/2)*x_data)")


class MeanFluctuationFlowMatchingTask(_PrescribedPathTask):
    """Linear Flow Matching on centered states conditioned on joint global means.

    Training/validation use the observed mean as the supervised condition.
    Generation must supply an independent prescribed target mean; no fallback
    to the reference field is allowed. All operations are in standardized
    conservative coordinates, with physical quadrature defining the mean.
    """
    def __init__(self,*,global_condition_center,global_condition_scale,
                 fixed_density_mean_standardized,**kwargs):
        super().__init__(**kwargs)
        self.global_condition_center = tuple(float(v) for v in global_condition_center)
        self.global_condition_scale = tuple(float(v) for v in global_condition_scale)
        self.fixed_density_mean_standardized = float(fixed_density_mean_standardized)
        if (self.state_fields != ("rho","rhou","rhov","rhow","rhoE")
                or not self.physical_nondimensionalization):
            raise ValueError("M51-A requires physically nondimensionalized ordered conservative fields")
        if (len(self.global_condition_center)!=4 or len(self.global_condition_scale)!=4
                or not all(math.isfinite(v) for v in self.global_condition_center)
                or not all(math.isfinite(v) and v>0 for v in self.global_condition_scale)
                or not math.isfinite(self.fixed_density_mean_standardized)):
            raise ValueError("invalid train-only global condition normalization")

    def _condition(self,batch,means):
        if (means.shape != (batch.num_graphs,5) or means.device != batch.inputs.device
                or means.dtype != batch.inputs.dtype or not torch.isfinite(means).all()):
            raise ValueError("one finite standardized conservative mean vector per graph required")
        names = tuple(f"global_mean:{c}" for c in batch.input_channels[1:])
        if set(names) & set(batch.conditioning_names):
            raise ValueError("global mean condition already supplied")
        center = means.new_tensor(self.global_condition_center)
        scale = means.new_tensor(self.global_condition_scale)
        condition = (means[:,1:]-center)/scale
        return replace(batch,conditioning=torch.cat((batch.conditioning,condition),dim=1),
                       conditioning_names=batch.conditioning_names+names)

    def prescribed_problem(self,batch,times,source):
        _validate_state_batch(batch)
        p = SpatialMeanProjection(batch)
        conditioned = self._condition(batch,p.means(batch.inputs))
        centered = p.center(batch.inputs)
        conditioned = replace(conditioned,inputs=centered,targets=centered)
        return _flow_problem(conditioned,times,p.center(source),
                             time_embedding_scale=self.time_embedding_scale)

    def effective_velocity(self,predicted,problem):
        return SpatialMeanProjection(problem).center(predicted)

    def training_loss(self,predictions,problem):
        # The effective model output, not the unconstrained raw head, is
        # compared with the projected conditional target.
        return super().training_loss(self.effective_velocity(predictions,problem),problem)

    @torch.no_grad()
    def sample_standardized(self,model,batch,*,steps,method="flow_ode",solver="heun",
                            sampling_eps=0.,final_denoise=False,sampling_seed=5678,
                            sampling_keys=None,target_means=None,step_observer=None):
        _validate_state_batch(batch)
        if method!="flow_ode" or solver!="heun" or sampling_eps!=0. or final_denoise:
            raise ValueError("M51-A requires deterministic Heun without terminal denoising")
        if target_means is None:
            raise ValueError("M51-A requires independently supplied target_means, never reference means")
        conditioned = self._condition(batch,target_means)
        if not torch.allclose(target_means[:,0],target_means[:,0].new_full(
                (batch.num_graphs,),self.fixed_density_mean_standardized),rtol=0.,atol=2e-6):
            raise ValueError("target density mean must match the qualified training mass")
        p = SpatialMeanProjection(batch)
        keys = _sampling_keys(batch,sampling_keys)
        source = p.center(_deterministic_sampling_source(batch,sampling_seed,keys))
        zero = torch.zeros_like(target_means)
        fluctuation = projected_heun(self,model,conditioned,source,zero,zero,steps=steps,
                                     projection=p,step_observer=step_observer)
        return p.with_mean(fluctuation,target_means)

    def training_summary_metadata(self):
        return dict(super().training_summary_metadata(),
            task="conditional_mean_fluctuation_flow_matching",
            path="x'_t=(1-t)*P*x_source+t*P*x_data",
            target_velocity="P*(x_data-x_source)",
            loss="equal sample MSE of projected model velocity and projected target",
            generation="projected Gaussian source, projected Heun, restore independent joint means",
            global_condition="training target means of momentum and energy, normalized by frozen training mean distribution",
            fixed_density_mean_standardized=self.fixed_density_mean_standardized,
            global_condition_center=list(self.global_condition_center),
            global_condition_scale=list(self.global_condition_scale))
