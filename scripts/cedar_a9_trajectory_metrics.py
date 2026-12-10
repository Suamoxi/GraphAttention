"""Memory-bounded statistics for periodic CEDAR A9 ODE trajectories.

Reuse the existing radial bin convention. All velocity statistics are in SI;
correlation lags are both in nodes and in units of the parent box length.
"""
from __future__ import annotations

import math
from itertools import product

import numpy as np

from graph_attention.evaluation.spectra_3d import _radial_bins_3d


def first_zero_integral(c):
    """Trapezoid to the first zero crossing; censored at the last available lag."""
    c = np.asarray(c, dtype=np.float64)
    if c.ndim != 1 or len(c) < 2 or not np.isfinite(c).all():
        raise ValueError("invalid normalized correlation")
    zeros = np.flatnonzero(c[1:] <= 0.) + 1
    j = int(zeros[0]) if zeros.size else len(c)
    area = float(np.sum((c[:j-1] + c[1:j]) * .5))
    if j < len(c):
        frac = float(c[j-1] / (c[j-1] - c[j]))
        area += .5 * float(c[j-1]) * frac
    return dict(integral_nodes=area, censored=not bool(zeros.size),
                first_zero_nodes=float(j-1+frac) if zeros.size else None)


def axial_correlation(power):
    """Mean over three coordinate-axis autocovariances, not radial averaging."""
    n = power.shape[0]
    directional = []
    for axis in range(3):
        other = tuple(a for a in range(3) if a != axis)
        curve = np.fft.ifft(power.sum(axis=other)).real[:n//2+1]
        if curve[0] <= 0 or not np.isfinite(curve).all():
            return None
        directional.append(curve / curve[0])
    directional = np.asarray(directional)
    curve = directional.mean(axis=0)
    scale = first_zero_integral(curve)
    return dict(correlation=curve.tolist(), directional=directional.tolist(),
                **scale, integral_over_L=scale["integral_nodes"]/n)


class PeriodicDiagnostics:
    """FFT statistics on the certified canonical unique Cartesian grid."""
    def __init__(self, grid, u_ref, channel_names):
        self.n = n = int(grid.shape[0])
        if (grid.shape != (n,)*3 or grid.source_shape != grid.shape
                or grid.periodic_endpoint_mode != "none" or n % 32
                or not np.array_equal(grid.linear_indices, np.arange(n**3))):
            raise ValueError("expected canonical CEDAR cubic torus")
        self.grid = grid
        self.u_ref = float(u_ref)
        self.names = tuple(channel_names)
        idx = {name.split(".",1)[0]:i for i,name in enumerate(self.names)}
        if len(idx) != 5 or set(idx) != {"rho","rhou","rhov","rhow","rhoE"}:
            raise ValueError("unexpected conservative field semantics")
        self.rho = idx["rho"]
        self.momentum = [idx[name] for name in ("rhou","rhov","rhow")]
        self.bins = n//2-1
        self.centers,self.radial_valid,self.bin_index,self.active = _radial_bins_3d(grid,self.bins)
        self.dk = grid.k_nyquist_min/self.bins
        self.k = self.centers[self.active]
        self.L = n*grid.spacing[0]
        m = np.rint(np.fft.fftfreq(n)*n).astype(np.int64)
        m2 = m[:,None,None]**2+m[None,:,None]**2+m[None,None,:]**2
        self.low = (m2>0)&(m2<16)
        self.middle = (m2>=16)&(m2<64)
        self.high = m2>=64
        # One representative per +/- wavevector; same physical integer modes
        # at every resolution. The 8-shell is safely below the n=32 Nyquist.
        self.modes = np.asarray([v for v in product(range(-8,9),repeat=3)
            if 0 < sum(x*x for x in v) <= 64
            and next(x for x in v if x != 0)>0], dtype=np.int64)
        self.mode_indices = tuple((self.modes[:,a]%n) for a in range(3))
        self.mode_norm = np.linalg.norm(self.modes,axis=1)
        self.stride = n//32
        self.block_sizes = tuple(b for b in (2,4,8,16,32,64) if b<n and n%b==0)

    def metadata(self):
        n = self.n
        return dict(n=n, nodes=n**3, box_length_m=self.L,
                    lag_nodes=list(range(n//2+1)),
                    lag_over_L=(np.arange(n//2+1)/n).tolist(),
                    k_rad_per_m=self.k.tolist(),
                    kL_over_2pi=(self.k*self.L/(2*np.pi)).tolist(),
                    spectral_bin_width_rad_per_m=self.dk,
                    spectral_support="sphere through minimum axis Nyquist; mean removed",
                    exact_mode_bands=["0<|m|<4","4<=|m|<8","|m|>=8"],
                    exact_mode_band_support="all Fourier modes, including cube corners",
                    pairwise_lattice_side=32,
                    low_mode_indices=self.modes.tolist(),
                    block_sizes_nodes=list(self.block_sizes))

    def measure(self, state):
        """Return scalar/curve record and compact vectors for ensemble comparisons."""
        n = self.n
        a = np.asarray(state,dtype=np.float64)
        if a.shape != (n**3,5):
            raise ValueError("unexpected state shape")
        rho = a[:,self.rho]
        nonfinite = ~np.isfinite(a).all(axis=1)
        badrho = np.isfinite(rho)&(rho<=0)
        valid = not bool((nonfinite|badrho).any())
        row = dict(valid=valid,nodes=n**3,invalid_nodes=int((nonfinite|badrho).sum()),
                   nonfinite_nodes=int(nonfinite.sum()),nonpositive_density_nodes=int(badrho.sum()))
        features = dict(lattice=np.zeros(32**3*3,dtype=np.float32),
                        low=np.zeros((len(self.modes),3),dtype=np.complex64))
        if not valid:
            return row,features
        row["mean_conservative_nondimensional"] = a.mean(axis=0).tolist()
        row["std_conservative_nondimensional"] = a.std(axis=0).tolist()
        u = a[:,self.momentum]/rho[:,None]
        if not np.isfinite(u).all():
            row.update(valid=False,velocity_nonfinite=True)
            return row,features
        u_mean = u.mean(axis=0)
        u -= u_mean
        u = u.reshape(n,n,n,3)
        # Match the existing physical specific KE convention; transform the
        # nondimensional velocity then scale by U_ref^2.
        scale2 = self.u_ref**2
        e = .5*np.sum(u*u,axis=-1)*scale2
        tke = float(e.mean())
        row.update(mean_velocity_m_s=(u_mean*self.u_ref).tolist(),
                   tke_m2_s2=tke,local_energy_std_m2_s2=float(e.std()))
        power = np.zeros((n,n,n),dtype=np.float64)
        low_coeff = np.empty((len(self.modes),3),dtype=np.complex64)
        for c in range(3):
            hat = np.fft.fftn(u[...,c],norm="ortho")
            power += .5*np.abs(hat)**2/(n**3)
            low_coeff[:,c] = hat[self.mode_indices]*(self.u_ref/math.sqrt(n**3))
        power *= scale2
        shell = np.bincount(self.bin_index,weights=power[self.radial_valid],
                            minlength=self.bins)[:self.bins]
        spectrum = (shell/self.dk)[self.active]
        if not np.isclose(power.sum(),tke,rtol=1e-9,atol=1e-10):
            raise ValueError("Parseval check failed")
        row.update(E_m3_per_s2=spectrum.tolist(),
                   spectrum_integral_m2_s2=float(shell.sum()),
                   exact_band_energy_m2_s2=[float(power[m].sum()) for m in
                                             (self.low,self.middle,self.high)],
                   velocity_correlation=axial_correlation(power),
                   spectral_peak_kL_over_2pi=float(self.k[np.argmax(spectrum)]*self.L/(2*np.pi)),
                   spectral_centroid_kL_over_2pi=float(np.dot(self.k,spectrum)/spectrum.sum()
                                                       *self.L/(2*np.pi)) if spectrum.sum()>0 else None)
        # Correlation of the local fluctuation-energy density, not just of u.
        # Its spatial mean is the snapshot TKE; the zero mode is removed here.
        eh = np.fft.fftn(e-e.mean(),norm="ortho")
        row["energy_correlation"] = axial_correlation(np.abs(eh)**2)
        row["block_energy_std_m2_s2"] = [
            float(e.reshape(n//b,b,n//b,b,n//b,b).mean(axis=(1,3,5)).std())
            for b in self.block_sizes]
        # Fixed common physical lattice, not a crop or a random node subset.
        # Demean on that lattice for a Pearson-like vector correlation.
        v = (u[::self.stride,::self.stride,::self.stride,:]*self.u_ref).reshape(-1,3)
        v -= v.mean(axis=0)
        features["lattice"] = v.astype(np.float32).reshape(-1)
        features["low"] = low_coeff
        return row,features


def gram_summary(vectors):
    """Normalized inner products for every distinct pair, no phase alignment."""
    a = np.asarray(vectors)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("invalid diversity features")
    norms = np.linalg.norm(a,axis=1)
    a = a[norms>0]
    norms = norms[norms>0]
    if len(a)<2:
        return dict(samples=len(a),pairs=0)
    a = a/norms[:,None]
    gram = (a @ a.conj().T).real
    pairs = gram[np.triu_indices(len(a),k=1)]
    return dict(samples=len(a),pairs=len(pairs),mean=float(pairs.mean()),
                mean_abs=float(np.abs(pairs).mean()),
                std=float(pairs.std()),min=float(pairs.min()),max=float(pairs.max()),
                quantiles=np.quantile(pairs,[.05,.5,.95]).tolist(),
                pairwise_values=pairs.tolist())


def phase_summary(coeff, mode_norm):
    """Mean resultant of unit phasors across samples, with amplitude weights."""
    z = np.asarray(coeff,dtype=np.complex128)
    magnitude = np.abs(z)
    usable = magnitude>1e-12
    count = usable.sum(axis=0)
    phase = np.divide(z,magnitude,out=np.zeros_like(z),where=usable)
    resultant = np.abs(phase.sum(axis=0))/np.maximum(count,1)
    weights = (magnitude*magnitude).mean(axis=0)
    bands = {}
    for label,select in (("low",mode_norm<4),("middle",(mode_norm>=4)&(mode_norm<=8))):
        keep = (count>=2)&select[:,None]
        w = weights[keep]
        q = resultant[keep]
        bands[label] = dict(mode_components=int(keep.sum()),
                            mean_resultant=float(q.mean()) if q.size else None,
                            energy_weighted_resultant=float(np.dot(q,w)/w.sum()) if w.sum()>0 else None,
                            mean_usable_samples=float(count[keep].mean()) if q.size else None)
    return bands


def moments(values):
    a = np.asarray(values,dtype=np.float64)
    return dict(mean=a.mean(axis=0).tolist(),std=a.std(axis=0).tolist(),
                min=a.min(axis=0).tolist(),max=a.max(axis=0).tolist())


def population(rows,features,diag):
    good = [i for i,r in enumerate(rows) if r["valid"]]
    result = dict(samples=len(rows),valid_samples=len(good),
                  invalid_node_fraction=sum(r["invalid_nodes"] for r in rows)/sum(r["nodes"] for r in rows))
    if not good:
        return result
    valid = [rows[i] for i in good]
    for name in ("tke_m2_s2","E_m3_per_s2","exact_band_energy_m2_s2",
                 "mean_conservative_nondimensional","std_conservative_nondimensional",
                 "mean_velocity_m_s","local_energy_std_m2_s2","block_energy_std_m2_s2",
                 "spectrum_integral_m2_s2","spectral_peak_kL_over_2pi",
                 "spectral_centroid_kL_over_2pi"):
        values=[r[name] for r in valid if r.get(name) is not None]
        if values:
            result[name]=moments(values)
    for name in ("velocity_correlation","energy_correlation"):
        curves=[r[name] for r in valid if r[name] is not None]
        if curves:
            averaged=np.asarray([r["correlation"] for r in curves]).mean(axis=0)
            scale=first_zero_integral(averaged)
            result[name]=dict(correlation=moments([r["correlation"] for r in curves]),
                              directional=moments([r["directional"] for r in curves]),
                              integral_nodes=moments([r["integral_nodes"] for r in curves]),
                              integral_over_L=moments([r["integral_over_L"] for r in curves]),
                              censored_samples=sum(r["censored"] for r in curves),
                              mean_curve_integral_nodes=scale["integral_nodes"],
                              mean_curve_integral_over_L=scale["integral_nodes"]/diag.n,
                              mean_curve_integral_censored=scale["censored"])
    lattice=np.stack([features[i]["lattice"] for i in good]).astype(np.float64)
    coeff=np.stack([features[i]["low"] for i in good]).astype(np.complex128)
    result["pairwise_common_lattice"]=gram_summary(lattice)
    result["pairwise_low_modes"]=gram_summary(coeff[:,diag.mode_norm<4].reshape(len(good),-1))
    result["phase_resultant"]=phase_summary(coeff,diag.mode_norm)
    mode_energy=.5*np.abs(coeff)**2
    result["low_mode_energy_per_signed_mode_m2_s2"]=moments(mode_energy)
    return result


def compare_to_reference(g,r):
    if not g["valid_samples"]:
        return {}
    a=np.asarray(g["E_m3_per_s2"]["mean"])
    b=np.asarray(r["E_m3_per_s2"]["mean"])
    def ratio(a,b):
        return float(a/b) if b>0 else None
    return dict(relative_spectrum_l1=float(np.abs(a-b).sum()/b.sum()),
                normalized_shape_l1=float(np.abs(a/a.sum()-b/b.sum()).sum()) if a.sum()>0 else None,
                tke_recovery=ratio(g["tke_m2_s2"]["mean"],r["tke_m2_s2"]["mean"]),
                tke_std_recovery=ratio(g["tke_m2_s2"]["std"],r["tke_m2_s2"]["std"]),
                exact_band_energy_recovery=[ratio(a,b) for a,b in zip(
                    g["exact_band_energy_m2_s2"]["mean"],r["exact_band_energy_m2_s2"]["mean"],strict=True)],
                exact_band_std_recovery=[ratio(a,b) for a,b in zip(
                    g["exact_band_energy_m2_s2"]["std"],r["exact_band_energy_m2_s2"]["std"],strict=True)])
