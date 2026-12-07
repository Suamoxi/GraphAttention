"""M47.13 trajectory diagnostics: compare generated, prescribed and reference rates.

Reuse M50.4 quadratic diagnostics in standardized conservative coordinates.
Momentum uses the frozen physical nondimensionalization and channel scales;
velocity is only reconstructed on finite, positive-density states.
"""
from __future__ import annotations

import numpy as np
import torch

from scripts.m50_covariance_trajectory import (
    OBSERVE, spectral_layout, transform, bilinear, observed, aggregate,
)
from scripts.m47_10_metrics import canonical_field, admissibility
from scripts.m47_7_covariance_metrics import spectral_tensor_audit
from graph_attention.tasks.flow_matching import _model_velocity

CHANNELS = ("rho", "rhou", "rhov", "rhow", "rhoE")
EDGES = np.linspace(-8., 8., 129)


def safe(x):
    if isinstance(x, dict):
        return {k: safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [safe(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def stats(x):
    a = np.asarray(x, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    return dict(count=int(a.size), mean=float(a.mean()) if a.size else None,
                std=float(a.std(ddof=1)) if a.size > 1 else None)


def alignment(q, rate, tangent_power):
    """Bandwise cosine; the M50 bilinear power omits the factor 1/2."""
    a = q["momentum_band_power"]
    b = tangent_power["momentum_band_power"]
    cross = rate["momentum_band_power"]/2
    norm = np.sqrt(np.maximum(a*b, 0))
    return dict(state_norm=np.sqrt(np.maximum(a, 0)),
                tangent_norm=np.sqrt(np.maximum(b, 0)),
                cosine=np.clip(np.divide(cross, norm, out=np.full_like(cross, np.nan),
                                         where=norm>0), -1, 1))


def zero_mode_budget(means, rates):
    """Stable centered population covariance; lambda is undefined at zero variance."""
    x = np.asarray(means, dtype=np.float64)
    v = np.asarray(rates, dtype=np.float64)
    a, b = x-x.mean(0), v-v.mean(0)
    var, cov = (a*a).mean(0), (a*b).mean(0)
    return dict(mean=x.mean(0), std=np.sqrt(var), variance=var, mean_rate=v.mean(0),
                variance_rate=2*cov,
                lambda_rate=np.divide(cov, var, out=np.full_like(var, np.nan), where=var>0))


def expected_zero_variance(n, target_means, t):
    return (1-t)**2/n + t*t*np.var(np.asarray(target_means,dtype=np.float64), axis=0)


def pdf_report(a, b):
    """Equal per-draw node counts, exact W1 on empirical sampled values."""
    a, b = np.concatenate(a, axis=0), np.concatenate(b, axis=0)
    if a.shape != b.shape or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("unmatched or nonfinite trajectory PDF samples")
    out = {}
    for c, name in enumerate(CHANNELS):
        x, y = a[:,c], b[:,c]

        def summary(v):
            mu, sd = v.mean(), v.std()
            z = (v-mu)/sd if sd>0 else None
            return dict(mean=mu, std=sd,
                        skewness=np.mean(z**3) if z is not None else None,
                        excess_kurtosis=np.mean(z**4)-3 if z is not None else None,
                        counts=np.histogram(v, EDGES)[0],
                        below=int(np.sum(v<EDGES[0])), above=int(np.sum(v>EDGES[-1])),
                        count=len(v))

        out[name] = dict(generated=summary(x), reference=summary(y),
                         wasserstein_standardized=np.abs(np.sort(x)-np.sort(y)).mean())
    # Preserve a common grid for selected joint conservative PDFs.
    pairs = {}
    edges = np.linspace(-8.,8.,65)
    for i,j in ((0,1),(0,2),(0,3),(0,4),(1,4),(2,4),(3,4)):
        h0 = np.histogram2d(a[:,i],a[:,j],bins=(edges,edges))[0]
        h1 = np.histogram2d(b[:,i],b[:,j],bins=(edges,edges))[0]
        pairs[CHANNELS[i]+"__"+CHANNELS[j]] = dict(generated=h0,reference=h1,
                 generated_outside=int(len(a)-h0.sum()),reference_outside=int(len(b)-h1.sum()))
    return dict(channels=out, edges=EDGES, generated_covariance=np.cov(a,rowvar=False,ddof=0),
                reference_covariance=np.cov(b,rowvar=False,ddof=0),
                joint_edges=edges,joint_counts=pairs)


def physical_summary(q, grid, uref, sample_idx):
    """No EOS assumption, no division by nonpositive density."""
    result = {"admissibility": admissibility(q), "velocity": None, "energy_joint": None}
    flat = q.reshape(-1,5)[sample_idx].astype(np.float64)
    valid = np.isfinite(flat).all(1)&(flat[:,0]>0)
    if valid.any():
        r = flat[valid]
        kinetic = np.sum(r[:,1:4]**2,axis=1)/(2*r[:,0])
        internal = r[:,4]-kinetic
        energy = np.column_stack((r[:,0],r[:,4],kinetic,internal))
        result["energy_joint"] = dict(columns=("rho","rhoE","rhoK","rhoInternal"),
            units="convectively nondimensional conservative densities",
            count=len(energy), invalid_internal=int(np.sum(internal<=0)),
            mean=energy.mean(0), std=energy.std(0),
            covariance=np.cov(energy,rowvar=False,ddof=0) if len(energy)>1 else None,
            quantiles=np.quantile(energy,[0,.01,.5,.99,1],axis=0))
    if np.isfinite(q).all() and (q[...,0]>0).all():
        u = uref*q[...,1:4].astype(np.float64)/q[...,0:1]
        centered = u-u.mean(axis=(0,1,2),keepdims=True)
        s = spectral_tensor_audit(u,grid,bins=32)
        result["velocity"] = dict(tke_m2_s2=.5*np.mean(np.sum(centered**2,axis=-1)),
            spectral={k:v for k,v in s.items() if k.startswith("E_") or k in
                ("k_rad_per_m","longitudinal_energy_fraction_integrated","cross_cancellation_integrated")})
    return result


class TrajectoryProbe:
    def __init__(self, grid, scales, scaler, channels, uref, target_means):
        self.grid, self.scales = grid, np.asarray(scales,dtype=np.float64)
        self.layout = spectral_layout(grid.shape,grid.spacing)
        self.scaler, self.channels, self.uref = scaler, channels, uref
        self.target_means = np.asarray(target_means)
        self.draws = {}
        self.samples = {s: [[],[]] for s in OBSERVE}

    def canonical(self,x):
        return canonical_field(x.detach().cpu().numpy(),self.grid)

    def evaluate(self, state, tangent, other=None):
        a = transform(self.canonical(state)[None],self.layout,self.scales)
        v = transform(self.canonical(tangent)[None],self.layout,self.scales)
        q,r = observed(a,v,self.layout)
        align = alignment(q,r,bilinear(v,v,self.layout))
        del v
        alt = None
        if other is not None:
            v = transform(self.canonical(other)[None],self.layout,self.scales)
            _, alt = observed(a,v,self.layout)
        return (q,r), align, alt

    def observer(self,key,initial,target,target_id,model,batch,task,steps):
        if steps!=50 or batch.num_graphs!=1:
            raise ValueError("trajectory protocol requires 50 Heun steps and one graph")
        indices = np.random.default_rng(20261207+int(key.rsplit("_",1)[1])).choice(
            self.layout["count"],min(8192,self.layout["count"]),replace=False)
        records = {"target_id":target_id,"global":[],"observations":{}}
        self.draws[key]=records
        delta=target-initial

        def observe(step,state):
            t=step/steps
            mean=state.mean(0,dtype=torch.float64).cpu().numpy()
            ref_mean=(initial.mean(0,dtype=torch.float64)*(1-t)
                      +target.mean(0,dtype=torch.float64)*t).cpu().numpy()
            records["global"].append(dict(step=step,t=t,generated=mean,reference=ref_mean))
            if step not in OBSERVE:
                return
            times=torch.full((1,),t,device=state.device,dtype=state.dtype)
            v=_model_velocity(model,batch,state,times,time_embedding_scale=task.time_embedding_scale)
            gen, ga, _ = self.evaluate(state,v)
            del v
            prescribed=(1-t)*initial+t*target
            vref=_model_velocity(model,batch,prescribed,times,time_embedding_scale=task.time_embedding_scale)
            ref, ra, exact = self.evaluate(prescribed,vref,other=delta)
            del vref
            # Same uniformly selected canonical nodes in both branches.
            for j,x in enumerate((state,prescribed)):
                self.samples[step][j].append(self.canonical(x).reshape(-1,5)[indices].copy())
            physical=[]
            for x in (state,prescribed):
                q=self.canonical(self.scaler.inverse(x,self.channels))
                physical.append(physical_summary(q,self.grid,self.uref,indices))
            records["observations"][step]=dict(generated=gen,learned_on_reference=ref,
                reference=(ref[0],exact),generated_alignment=ga,reference_alignment=ra,
                generated_physical=physical[0],reference_physical=physical[1])
        return observe

    def report(self):
        completed=[d for d in self.draws.values()
                   if len(d["global"])==51 and len(d["observations"])==len(OBSERVE)]
        if len(completed)!=len(self.draws):
            raise RuntimeError("incomplete trajectory coverage; inspect replicate status")
        out={"per_draw":self.draws,"by_step":{},"global_by_step":[]}
        for step in range(51):
            vals=[d["global"][step] for d in completed]
            t=step/50
            a=np.asarray([v["generated"] for v in vals])
            b=np.asarray([v["reference"] for v in vals])
            out["global_by_step"].append(dict(step=step,t=t,generated_mean=a.mean(0),
                generated_variance=a.var(0),empirical_reference_mean=b.mean(0),
                empirical_reference_variance=b.var(0),
                analytic_reference_variance=expected_zero_variance(
                    self.layout["count"],self.target_means,t),
                analytic_reference_variance_rate=-2*(1-t)/self.layout["count"]
                    +2*t*np.var(self.target_means,axis=0)))
        start=np.asarray([d["global"][0]["generated"] for d in completed])
        end=np.asarray([d["global"][-1]["generated"] for d in completed])
        delta=end-start
        cov=((start-start.mean(0))*(delta-delta.mean(0))).mean(0)
        out["endpoint_zero_mode_variance_budget"]=dict(source=start.var(0),
            increment=delta.var(0),twice_source_increment_covariance=2*cov,
            endpoint=end.var(0),closure_error=end.var(0)-start.var(0)-delta.var(0)-2*cov)
        for step in OBSERVE:
            obs=[d["observations"][step] for d in completed]
            row={}
            for arm in ("generated","learned_on_reference","reference"):
                rec=[r[arm] for r in obs]
                row[arm]=aggregate(rec)
                row[arm]["stable_zero_mode"]=zero_mode_budget(
                    np.concatenate([r[0]["zero_mode_mean"] for r in rec]),
                    np.concatenate([r[1]["zero_mode_mean"] for r in rec]))
            row["momentum_rate_error_on_reference"]=(
                np.asarray(row["learned_on_reference"]["momentum_band_power"]["mean_rate"])
                -np.asarray(row["reference"]["momentum_band_power"]["mean_rate"]))
            row["momentum_rate_error_from_state_distribution"]=(
                np.asarray(row["generated"]["momentum_band_power"]["mean_rate"])
                -np.asarray(row["learned_on_reference"]["momentum_band_power"]["mean_rate"]))
            row["pdf"]=pdf_report(*self.samples[step])
            out["by_step"][step]=row
        return safe(out)
