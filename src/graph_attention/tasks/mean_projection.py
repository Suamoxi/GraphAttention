"""Physical spatial-mean projection on packed node fields.

Uniform weights are permitted only on a qualified periodic Cartesian quotient.
Other meshes require explicit physical node integration weights.
"""
from __future__ import annotations

import math
import torch

from .flow_matching import _model_velocity


class SpatialMeanProjection:
    def __init__(self, batch):
        self.counts = tuple(int(n) for n in (batch.ptr[1:] - batch.ptr[:-1]).tolist())
        if not self.counts or min(self.counts) <= 0 or sum(self.counts) != len(batch.inputs):
            raise ValueError("invalid packed graph sizes")
        self.batch_index = batch.batch_index
        self.channels = batch.inputs.shape[1]
        weights = batch.node_weights
        self.weights = None
        if weights is None:
            metadata = batch.source.mesh_metadata
            if len(metadata) != len(self.counts) or any(
                m.get("periodic_endpoint_policy") != "periodic_quotient"
                or math.prod(m.get("unique_grid_shape", ())) != n
                for m, n in zip(metadata, self.counts, strict=True)
            ):
                raise ValueError("unweighted mean requires qualified periodic quotient; otherwise supply physical node weights")
        else:
            if (weights.shape != (sum(self.counts),) or weights.device != batch.inputs.device
                    or not weights.is_floating_point() or not torch.isfinite(weights).all()
                    or bool((weights < 0).any())):
                raise ValueError("invalid physical node weights")
            parts = weights.double().split(self.counts)
            if any(float(w.sum()) <= 0 for w in parts):
                raise ValueError("zero physical weight in graph")
            self.weights = tuple(w/w.sum() for w in parts)

    def means(self, x):
        if x.shape != (sum(self.counts), self.channels):
            raise ValueError("unexpected packed field shape")
        # FP64 reduction is important for near-constant density and tiny
        # bulk momenta. The state/velocity and gradients remain in input dtype.
        if self.weights is None and len(set(self.counts)) == 1:
            return x.reshape(len(self.counts), self.counts[0], self.channels).mean(
                dim=1, dtype=torch.float64).to(x.dtype)
        parts = x.split(self.counts)
        if self.weights is None:
            return torch.stack([p.mean(0, dtype=torch.float64) for p in parts]).to(x.dtype)
        return torch.stack([(p.double()*w[:, None]).sum(0)
                            for p,w in zip(parts,self.weights,strict=True)]).to(x.dtype)

    def center(self, x):
        return x - self.means(x)[self.batch_index]

    def with_mean(self, x, means):
        if (means.shape != (len(self.counts), self.channels)
                or means.dtype != x.dtype or means.device != x.device):
            raise ValueError("prescribed means must match graph/channel shape, device and dtype")
        return self.center(x) + means[self.batch_index]


@torch.no_grad()
def projected_heun(task, model, batch, state, mean0, mean1, *, steps, projection=None,
                   step_observer=None):
    """Integrate P v + (mean1-mean0) on the affine linear mean path.

    Project the predicted velocity, the Heun predictor and accepted state;
    projection of the two states also removes accumulated floating-point drift.
    The input state must already have mean0 (up to floating-point rounding).
    """
    if isinstance(steps,bool) or not isinstance(steps,int) or steps <= 0:
        raise ValueError("positive integer steps required")
    p = projection if projection is not None else SpatialMeanProjection(batch)
    if not torch.allclose(p.means(state),mean0,rtol=0.,atol=2e-6):
        raise ValueError("initial state does not have the requested initial mean")
    if not torch.isfinite(mean0).all() or not torch.isfinite(mean1).all():
        raise ValueError("nonfinite prescribed means")
    delta = mean1-mean0
    dt = 1./steps
    if step_observer is not None:
        step_observer(0,state)
    def drift(x,t):
        times = torch.full((batch.num_graphs,),t,dtype=x.dtype,device=x.device)
        v = _model_velocity(model,batch,x,times,time_embedding_scale=task.time_embedding_scale)
        return p.with_mean(v,delta)
    for i in range(steps):
        t,next_t = i/steps,(i+1)/steps
        prescribed = (1-next_t)*mean0+next_t*mean1
        k1 = drift(state,t)
        predictor = p.with_mean(state+dt*k1,prescribed)
        k2 = drift(predictor,next_t)
        state = p.with_mean(state+.5*dt*(k1+k2),prescribed)
        if step_observer is not None:
            step_observer(i+1,state)
    if not torch.isfinite(state).all():
        raise ValueError("nonfinite projected generation")
    return state
