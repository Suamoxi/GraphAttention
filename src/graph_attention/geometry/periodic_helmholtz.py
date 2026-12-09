"""Real-compatible Fourier Helmholtz operations for periodic Cartesian HIT."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

N = 32

class RealHelmholtz:
    """Orthogonal, real-compatible periodic Fourier projection.

    On an even grid the collocated real spectral derivative sets the Nyquist
    symbol to zero on each axis. Eight modes then have all derivative symbols
    zero (including k=0). Keep these modes unchanged, reporting the seven
    nonzero null modes separately rather than silently assigning them to a
    longitudinal or transverse branch. The historical M47 diagnostic uses a
    different Nyquist convention and is retained for comparison only.
    """

    def __init__(self, order, device, dtype=torch.float32, n=N):
        if n < 4 or n % 2:
            raise ValueError("expected an even cubic grid")
        self.n = n
        self.order = torch.as_tensor(order, dtype=torch.long, device=device)
        self.inverse_order = self.order.argsort()
        if self.order.shape != (n**3,) or not torch.equal(
            self.order.sort().values, torch.arange(n**3, device=device)
        ):
            raise ValueError("invalid native-to-Cartesian permutation")
        k = torch.fft.fftfreq(n, d=1/n, device=device, dtype=dtype)
        k[n//2] = 0
        wave = torch.stack(torch.meshgrid(k,k,k,indexing="ij"),dim=-1)
        radius = torch.linalg.vector_norm(wave,dim=-1)
        self.active = radius > 0
        self.unit = wave / radius.clamp_min(1)[...,None]

    def decompose(self, momentum):
        if momentum.ndim != 3 or momentum.shape[1:] != (self.n**3,3):
            raise ValueError("expected [batch,n^3,3] momentum")
        v = momentum.index_select(1,self.order).reshape(-1,self.n,self.n,self.n,3)
        f = torch.fft.fftn(v,dim=(1,2,3),norm="forward")
        d = (f*self.unit).sum(dim=-1,keepdim=True)*self.unit
        s = (f-d)*self.active[...,None]
        null = f*(~self.active)[...,None]
        return s,d,null

    @staticmethod
    def energy(modes):
        s,d,null = modes
        def halfnorm(f):
            return .5*f.abs().square().sum(dim=(1,2,3,4))
        es,ed,en = halfnorm(s),halfnorm(d),halfnorm(null)
        e0 = .5*null[:,0,0,0,:].abs().square().sum(dim=-1)
        en = (en-e0).clamp_min(0)
        return torch.stack((es+ed+en,es,ed,en,e0),dim=-1)

    def recolor(self, momentum, a_s, a_d):
        s,d,null = self.decompose(momentum)
        f = a_s*s+a_d*d+null
        v = torch.fft.ifftn(f,dim=(1,2,3),norm="forward")
        limit = 1e-5*max(float(v.real.abs().max()),1.)
        if float(v.imag.abs().max()) > limit:
            raise ValueError("Fourier recoloring violated real-valued conjugacy")
        v = v.real.reshape(-1,self.n**3,3).index_select(1,self.inverse_order)
        return v, self.energy((s,d,null))



class FixedHITMomentum:
    """Cache per-device geometry for a fixed, packed 32^3 periodic mesh.

    Input is the original five standardized conservative channels. The
    projection acts on nondimensional momentum AFTER undoing its anisotropic
    channel scales. Constant and derivative-null modes are retained in the
    original state. No mesh-generalization or partition execution is intended.
    """

    def __init__(self, momentum_scale):
        scales = tuple(float(v) for v in momentum_scale)
        if len(scales) != 3 or not all(np.isfinite(v) and v > 0 for v in scales):
            raise ValueError("need three positive finite frozen momentum scales")
        self.scales = scales
        self.cache = {}

    def prepare(self, inputs, coords):
        from graph_attention.evaluation.spectra_3d import infer_cartesian_grid_3d

        n = N**3
        if (inputs.ndim != 2 or inputs.shape[1] != 5 or inputs.shape[0] % n
            or coords.shape != (inputs.shape[0],3) or inputs.dtype not in (torch.float32,torch.float64)
            or coords.device != inputs.device):
            raise ValueError("expected FP32/64 packed unique periodic HIT conservative states")
        packed = coords.reshape(-1,n,3)
        key = (inputs.device, inputs.dtype)
        if key not in self.cache:
            grid = infer_cartesian_grid_3d(packed[0].detach().cpu().numpy(),periodic_endpoint_mode="none")
            if grid.shape != (N,N,N) or not np.allclose(grid.spacing,grid.spacing[0],rtol=1e-6,atol=0):
                raise ValueError("expected a complete uniform cubic periodic HIT grid")
            # A normal tensor is needed even if first called under inference_mode.
            with torch.inference_mode(False):
                anchor = packed[0].detach().clone()
                projector = RealHelmholtz(np.argsort(grid.linear_indices),inputs.device,dtype=inputs.dtype)
                scale = torch.tensor(self.scales,device=inputs.device,dtype=inputs.dtype)
            self.cache[key] = (anchor,projector,scale)
        anchor,projector,scale = self.cache[key]
        if not torch.equal(packed,anchor.expand_as(packed)):
            raise ValueError("HIT native node order or coordinates changed")
        return inputs.reshape(-1,n,5),projector,scale

    def recolor(self, inputs, coords, a_s, a_d):
        z,p,scale = self.prepare(inputs,coords)
        modified,_ = p.recolor(z[...,1:4]*scale,a_s,a_d)
        result = z.clone()
        result[...,1:4] = modified/scale
        return result.reshape_as(inputs)

    def features(self, inputs, coords):
        z,p,scale = self.prepare(inputs,coords)
        s,d,_ = p.decompose(z[...,1:4]*scale)
        def native(f):
            v = torch.fft.ifftn(f,dim=(1,2,3),norm="forward").real
            return v.reshape(-1,N**3,3).index_select(1,p.inverse_order)/scale
        return torch.cat((native(s),native(d)),dim=-1).reshape(-1,6)


class HelmholtzInputFeatures(nn.Module):
    """H1: add six instantaneous momentum features to the input embedding.

    Two linear terms are exactly an 11-channel input embedding with the old
    five columns preserved. New columns start at zero. No output projection.
    """

    def __init__(self, hidden_dim, momentum_scale):
        super().__init__()
        self.operator = FixedHITMomentum(momentum_scale)
        with torch.random.fork_rng(devices=[]):
            self.projection = nn.Linear(6,hidden_dim,bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, inputs, coords):
        return self.projection(self.operator.features(inputs,coords))
