"""Suppress cross-frame updates along a receiver's local temporal change."""
import torch
import numpy as np

from .evidence import apply_plan

MODES=("full","drop","dual","stop","scale","project")
TREATMENTS=MODES[3:]
CELLS=64


def residuals(r,d,same):
    """Per-link projection, norm control and source energy fractions in FP32."""
    den=d.square().sum(1,keepdim=True)
    coefficient=torch.where(den>1e-12,(r*d).sum(1,keepdim=True)/den.clamp_min(1e-12),0.)
    orthogonal=torch.where(same[:,None],0.,r-coefficient*d)
    energy=r.square().sum(1,keepdim=True)
    ratio=torch.where(energy>0,orthogonal.square().sum(1,keepdim=True)/
                      energy.clamp_min(torch.finfo(energy.dtype).tiny),0.).clamp(0.,1.)
    scale=ratio.sqrt()
    return orthogonal,r*scale,scale.flatten()


def mix(v,chosen,mode,diagnostic=False):
    """Use the original FP32 mixing path, normalizing before any interventions."""
    if mode not in TREATMENTS or v.ndim!=2 or v.shape[0]!=512:
        raise ValueError("Expected an eight-frame treatment")
    links=chosen.links
    cross=[(a,b,w) for a,b,w in links if a//CELLS!=b//CELLS]
    if not cross:
        return apply_plan(v,chosen),[]
    slots={k:i for i,k in enumerate(chosen.kept)}
    if len({a for a,b,w in links})!=len(links) or any(
            a in slots or b not in slots or not 0<=a<512 or not 0<w<=1.00001
            or abs(a//CELLS-b//CELLS)>1 for a,b,w in links):
        raise ValueError("Invalid temporal assignments")
    mat=np.zeros((len(slots),len(v)),dtype=np.float32)
    for a,b,w in links:
        mat[slots[b],a]=w
    weights=torch.from_numpy(mat).to(v.device)
    total=weights.sum(1,keepdim=True)
    values=v.float()
    base=values[chosen.kept]
    index=torch.tensor([(a,b,a//CELLS*CELLS+b%CELLS,slots[b]) for a,b,w in cross],
                       device=v.device,dtype=torch.long)
    a,b,h,pos=index.T
    changes=values[a]-values[b]
    info=[]
    if mode=="stop":
        correction=-changes
    else:
        y,scaled,gain=residuals(changes,values[h]-values[b],a==h)
        correction=(y if mode=="project" else scaled)-changes
        if diagnostic:
            info=gain.tolist()
    # Each omitted source is assigned once. Dense multiplication avoids atomics.
    adjusted=values.clone()
    adjusted[a]=values[a]+correction
    pooled=(weights@adjusted)/total.clamp_min(1e-8)
    result=torch.where(total>0,torch.lerp(base,pooled,.25),base)
    return result.to(v.dtype),info
