"""Real-compatible Fourier Helmholtz operations for periodic Cartesian HIT."""
from __future__ import annotations

import torch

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
