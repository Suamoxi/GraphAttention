"""M47.13 endpoint diversity on the unique periodic Cartesian lattice."""
from __future__ import annotations

import numpy as np
import torch
from scripts.m47_13_trajectory import safe, stats
from scripts.m47_generation_metrics import wasserstein_1d

PREFIXES = (4,8,16,24,30)


def phase_modes(shape, limit=2048):
    """Select independent nonzero modes from the rFFT lattice, no Nyquist planes."""
    n,m,l=shape
    i,j,k=np.indices((n,m,l//2+1),dtype=np.int32)
    keep=(k>0)|((k==0)&((i*m+j)<((-i)%n*m+(-j)%m)))
    for axis,sz in zip((i,j,k),shape):
        if sz%2==0:
            keep &= axis!=sz//2
    radius=np.sqrt((np.fft.fftfreq(n)[i]*2)**2+
                   (np.fft.fftfreq(m)[j]*2)**2+
                   (np.fft.rfftfreq(l)[k]*2)**2)
    rng=np.random.default_rng(20261207)
    out={}
    for lo,hi in ((0,.25),(.25,.5),(.5,1.)):
        ix=np.flatnonzero(keep&(radius>0)&(radius>=lo)&
                          ((radius<=hi) if hi==1. else (radius<hi)))
        if len(ix)>limit:
            ix=np.sort(rng.choice(ix,size=limit,replace=False))
        if len(ix):
            out[f"{lo:g}-{hi:g}"]=ix
    return out


def structure_functions(u):
    """Axial increments; average x/y/z directions and both transverse components."""
    out={}
    for lag in (1,2,4,8,min(u.shape[:3])//4):
        if lag<1 or lag>=min(u.shape[:3]) or str(lag) in out:
            continue
        row={}
        for p in (2,4,6):
            longitudinal,transverse=[],[]
            for a in range(3):
                d=(np.roll(u,-lag,axis=a)-u).astype(np.float64)
                longitudinal.append(np.mean(np.abs(d[...,a])**p))
                transverse.extend(np.mean(np.abs(d[...,b])**p) for b in range(3) if b!=a)
            row[str(p)]=dict(longitudinal=np.mean(longitudinal),transverse=np.mean(transverse))
        out[str(lag)]=row
    return out


def velocity_features(q,uref,modes):
    if not np.isfinite(q).all() or np.any(q[...,0]<=0):
        return None
    u=(uref*q[...,1:4]/q[...,0:1]).astype(np.float32)
    mean=u.mean(axis=(0,1,2),dtype=np.float64)
    u-=mean.astype(np.float32)
    norm=np.sqrt(np.einsum("i,i->",u.reshape(-1),u.reshape(-1),dtype=np.float64))
    if not np.isfinite(norm) or norm<=0:
        return None
    structure=structure_functions(u)
    # Torch CPU FFT preserves complex64; store only half the Fourier lattice.
    f=torch.fft.rfftn(torch.from_numpy(u/norm),dim=(0,1,2)).numpy()
    phases={}
    for band,ix in modes.items():
        z=f.reshape(-1,3)[ix]
        valid=np.abs(z)>np.max(np.abs(f),axis=(0,1,2))[None,:]*1e-7
        phases[band]=np.divide(z,np.abs(z),out=np.zeros_like(z),where=valid)
    return dict(fft=f,phase=phases,structure=structure,mean=mean,
                std=u.std(axis=(0,1,2),dtype=np.float64))


def periodic_correlation(f,g,shape):
    """Normalized centered vector cross-correlation with all periodic shifts."""
    product=np.sum(f.conj()*g,axis=-1)
    corr=torch.fft.irfftn(torch.from_numpy(product),s=shape,dim=(0,1,2)).numpy()
    peak=np.unravel_index(np.argmax(corr),shape)
    return float(corr[0,0,0]),float(corr[peak]),list(map(int,peak))


def phase_matrix(a,b):
    num=(a@b.conj().T).real
    count=(np.abs(a)>0).astype(np.float32)@(np.abs(b)>0).astype(np.float32).T
    return np.divide(num,count,out=np.full_like(num,np.nan),where=count>0)


def phase_concentration(a):
    """Unbiased squared resultant, using the number of valid draws for each mode."""
    n=(np.abs(a)>0).sum(axis=0)
    s=np.abs(a.sum(axis=0))**2
    v=np.divide(s-n,n*(n-1),out=np.full_like(s,np.nan),where=n>1)
    return stats(v)


def pair_stats(m,same):
    a=m[np.triu_indices(len(m),1)] if same else m.ravel()
    return dict(statistics=stats(a),absolute=stats(np.abs(a)),matrix=m)


def convergence(values,pair=False):
    a=np.asarray(values,dtype=float)
    n=len(a)
    rng=np.random.default_rng(20261207)
    out={}
    for k in PREFIXES:
        if k>n:
            continue

        def evaluate(ix):
            s=a[np.ix_(ix,ix)][np.triu_indices(k,1)] if pair else a[ix]
            return stats(s)

        estimates=[evaluate(np.sort(rng.choice(n,k,replace=False))) for _ in range(100 if k<n else 1)]
        out[str(k)]={"prefix":evaluate(np.arange(k))}
        for metric in ("mean","std"):
            vals=[x[metric] for x in estimates if x[metric] is not None]
            out[str(k)][metric+"_subset_p05_p50_p95"]=np.percentile(vals,[5,50,95]) if vals else None
    return out


class DiversityProbe:
    def __init__(self,shape,uref):
        self.shape=tuple(shape)
        self.uref=uref
        self.modes=phase_modes(self.shape)
        self.rows={c:[] for c in ("validation","training_thinned","generated")}

    def add(self,cohort,key,q,row,pdf):
        f=velocity_features(q,self.uref,self.modes) if q is not None else None
        values={}
        if q is not None:
            for name,mu,sd in zip(("rho","rhou","rhov","rhow","rhoE"),
                   q.mean((0,1,2),dtype=np.float64),q.std((0,1,2),dtype=np.float64)):
                values["mean_"+name]=mu
                values["width_"+name]=sd
        if f is not None:
            for i,c in enumerate(("u","v","w")):
                values["mean_"+c]=f["mean"][i]
                values["width_"+c]=f["std"][i]
        s=row.get("spectral")
        values.update(tke=row.get("tke_m2_s2"),
            invalid_fraction=row["unique_admissibility"]["density_or_internal_energy_invalid_fraction"],
            longitudinal_fraction=s["longitudinal_energy_fraction_integrated"] if s else None,
            cross_cancellation=s["cross_cancellation_integrated"] if s else None)
        if s:
            # Shell centers in rad/m; assign normalized bands with the M50 boundaries.
            # Grid spacing is supplied by the caller below.
            k=np.asarray(s["k_rad_per_m"])/self.nyquist
            for lo,hi in ((0,.25),(.25,.5),(.5,1.)):
                mask=(k>=lo)&((k<=hi) if hi==1. else (k<hi))
                for kind in ("total","longitudinal","transverse"):
                    val=np.asarray(s["E_"+kind+"_m3_per_s2"])
                    values[f"{kind}_band_{lo:g}-{hi:g}"]=float(val[mask].sum()) if mask.any() else None
        for c,v in pdf.items():
            values["sample_mean_"+c]=float(np.mean(v))
            values["sample_width_"+c]=float(np.std(v))
        self.rows[cohort].append(dict(key=key,features=f,metrics=values,
                 pdf={c:np.sort(v) for c,v in pdf.items()}))

    def report(self,reference_pdf):
        out={"mode_counts":{k:len(v) for k,v in self.modes.items()},"cohorts":{},"pairs":{},"convergence":{}}
        for c,rr in self.rows.items():
            names=sorted(set().union(*(r["metrics"].keys() for r in rr)))
            out["cohorts"][c]=dict(keys=[r["key"] for r in rr],records=[
                dict(key=r["key"],metrics=r["metrics"],
                     structure=r["features"]["structure"] if r["features"] else None) for r in rr],
                velocity_valid=sum(r["features"] is not None for r in rr),
                statistics={k:stats([r["metrics"].get(k) for r in rr]) for k in names})
            if c=="generated":
                out["convergence"]["scalar"]={k:convergence([r["metrics"].get(k) for r in rr]) for k in names}
        for left,right in (("validation","validation"),("training_thinned","training_thinned"),
                            ("generated","generated"),("generated","validation"),("generated","training_thinned")):
            same=left==right
            x,y=self.rows[left],self.rows[right]
            a,b=([r for r in rr if r["features"] is not None] for rr in (x,y))
            pair=dict(keys_left=[r["key"] for r in a],keys_right=[r["key"] for r in b],
                      pdf_keys_left=[r["key"] for r in x],pdf_keys_right=[r["key"] for r in y])
            if a and b:
                corr=np.empty((len(a),len(b)))
                peak=np.empty_like(corr)
                shifts=np.zeros((*corr.shape,3),dtype=np.int32)
                for i,r in enumerate(a):
                    for j,s in enumerate(b):
                        if same and j<i:
                            corr[i,j],peak[i,j]=corr[j,i],peak[j,i]
                            shifts[i,j]=(-shifts[j,i])%np.asarray(self.shape)
                        else:
                            corr[i,j],peak[i,j],shifts[i,j]=periodic_correlation(
                                r["features"]["fft"],s["features"]["fft"],self.shape)
                pair["unshifted"]=pair_stats(corr,same)
                pair["periodic_peak"]=pair_stats(peak,same)
                pair["peak_shift_nodes"]=shifts
                pair["phase"]={}
                for band in self.modes:
                    comp={}
                    for i,c in enumerate(("u","v","w")):
                        aa=np.stack([r["features"]["phase"][band][:,i] for r in a])
                        bb=np.stack([r["features"]["phase"][band][:,i] for r in b])
                        mat=phase_matrix(aa,bb)
                        comp[c]=pair_stats(mat,same)
                        if same:
                            comp[c]["corrected_concentration"]=phase_concentration(aa)
                        if left==right=="generated" and len(a)==len(x):
                            out["convergence"].setdefault("phase",{}).setdefault(band,{})[c]=convergence(mat,True)
                    pair["phase"][band]=comp
                if left==right=="generated" and len(a)==len(x):
                    out["convergence"]["unshifted"]=convergence(corr,True)
                    out["convergence"]["periodic_peak"]=convergence(peak,True)
            pair["pdf_w1"]={}
            for c,ref in reference_pdf.items():
                sd=ref.get("reference_std")
                if not sd or sd<=0:
                    continue
                mat=np.full((len(x),len(y)),np.nan)
                for i,r in enumerate(x):
                    for j,s in enumerate(y):
                        if same and j<i:
                            mat[i,j]=mat[j,i]
                        elif c in r["pdf"] and c in s["pdf"]:
                            p,q=r["pdf"][c],s["pdf"][c]
                            mat[i,j]=(np.abs(p-q).mean() if len(p)==len(q) else wasserstein_1d(p,q))/sd
                pair["pdf_w1"][c]=pair_stats(mat,same)
                if left==right=="generated":
                    out["convergence"].setdefault("pdf_dispersion",{})[c]=convergence(mat,True)
                if left=="generated" and right=="validation":
                    d=[np.mean(r[np.isfinite(r)]) if np.isfinite(r).any() else np.nan for r in mat]
                    out["convergence"].setdefault("pdf_accuracy",{})[c]=convergence(d)
            out["pairs"][left+"__"+right]=pair
            print("[M47.13] diversity pairs",left,right,flush=True)
        return safe(out)
