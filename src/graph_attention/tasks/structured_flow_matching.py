"""Opt-in structured-source flow matching for periodic Cartesian HIT.

The model and five-channel regression objective are unchanged. Only the
Gaussian source is linearly recolored, consistently at train/val/inference.
"""
from __future__ import annotations

import math

import torch

from graph_attention.geometry.periodic_helmholtz import FixedHITMomentum, N
from .flow_matching import (
    FlowMatchingTask, _validate_state_batch, _flow_problem,
    _deterministic_validation_inputs, _deterministic_sampling_source,
    _sampling_keys,
)


class StructuredMomentumFlowMatchingTask(FlowMatchingTask):
    initial_state_distribution = "train_matched_helmholtz_gaussian_v1"

    def __init__(self, *, momentum_scale, a_s, a_d, profile_sha256, **kwargs):
        super().__init__(**kwargs)
        self.a_s, self.a_d = float(a_s), float(a_d)
        self.profile_sha256 = str(profile_sha256)
        if (not self.physical_nondimensionalization
            or not all(math.isfinite(x) and x > 0 for x in (self.a_s,self.a_d))
            or len(self.profile_sha256) != 64):
            raise ValueError("invalid frozen structured-prior configuration")
        if not math.isclose((2*self.a_s**2+self.a_d**2)/3,1.,rel_tol=1e-10):
            raise ValueError("P4 requires a matched-energy repartition")
        self.operator = FixedHITMomentum(momentum_scale)

    def recolor(self, batch, source):
        if (tuple(batch.input_channels)!=("rho.value","rhou.x","rhov.y","rhow.z","rhoE.value")
            or tuple((batch.ptr[1:]-batch.ptr[:-1]).tolist())!=(N**3,)*batch.num_graphs):
            raise ValueError("structured prior is restricted to fixed periodic HIT")
        if not all(m.get("periodic_endpoint_policy")=="periodic_quotient"
                   for m in batch.source.mesh_metadata):
            raise ValueError("periodic quotient required")
        return self.operator.recolor(source,batch.coords,self.a_s,self.a_d)

    def make_training_problem(self, batch, *, generator=None):
        _validate_state_batch(batch)
        # Match the original RNG order, then recolor deterministically.
        times=torch.rand((batch.num_graphs,),device=batch.inputs.device,
                         dtype=batch.inputs.dtype,generator=generator)
        source=torch.randn(batch.inputs.shape,device=batch.inputs.device,
                           dtype=batch.inputs.dtype,generator=generator)
        return _flow_problem(batch,times,self.recolor(batch,source),
                             time_embedding_scale=self.time_embedding_scale)

    def make_validation_problem(self,batch):
        _validate_state_batch(batch)
        times,source=_deterministic_validation_inputs(batch,self.validation_seed)
        return _flow_problem(batch,times,self.recolor(batch,source),
                             time_embedding_scale=self.time_embedding_scale)

    @torch.no_grad()
    def sample_standardized(self,model,batch,*,sampling_seed=5678,sampling_keys=None,
                            method="flow_ode",initial_source=None,**kwargs):
        _validate_state_batch(batch)
        if (method!="flow_ode" or initial_source is not None
            or kwargs.get("state_mask") is not None or kwargs.get("initial_source_index") is not None):
            raise ValueError("P4 uses its configured structured Gaussian prior and unmasked ODE")
        keys=_sampling_keys(batch,sampling_keys)
        source=self.recolor(batch,_deterministic_sampling_source(batch,sampling_seed,keys))
        return super().sample_standardized(model,batch,method=method,sampling_seed=sampling_seed,
            sampling_keys=keys,initial_source=source,**kwargs)

    def training_summary_metadata(self):
        value=super().training_summary_metadata()
        value.update(initial_state_distribution=self.initial_state_distribution,
            path="x_t=(1-t)*A*g+t*x_data",target_velocity="x_data-A*g",
            prior=dict(a_s=self.a_s,a_d=self.a_d,momentum_scale=list(self.operator.scales),
                       profile_sha256=self.profile_sha256,derivative_null_modes="unchanged"))
        return value
