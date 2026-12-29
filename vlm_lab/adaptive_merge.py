"""Dimension-independent local residual fusion. No text, options or labels enter the gate."""
from functools import lru_cache
from typing import NamedTuple
import numpy as np
import torch
import torch.nn.functional as F

FEATURES=("bias","similarity","question","relative","spread","temporal","load","novelty")
K=176


class Merge(NamedTuple):
    base: torch.Tensor
    residual: torch.Tensor
    features: torch.Tensor
    support: torch.Tensor


@lru_cache(maxsize=8)
def geometry(grid,device):
    n=int(np.prod(grid))
    k=torch.arange(n,device=device)
    f=k//(grid[1]*grid[2])
    y=k//grid[2]%grid[1]
    x=k%grid[2]
    pos=torch.stack((f,y,x),1)
    near=(pos[:,None]-pos[None,:]).abs().amax(-1)==1
    return near,f


def describe(values,keys,kept,weights,grid):
    """One unselected token can enter at most one pool. No reassignment across distant frames."""
    n=int(np.prod(grid))
    if values.ndim!=2 or keys.ndim!=2 or len(values)!=n or len(keys)!=n or len(weights)!=n:
        raise ValueError("Mismatched feature grid")
    device=values.device
    ix=torch.as_tensor(kept,device=device,dtype=torch.long)
    if not 0<len(ix)<=n:
        raise ValueError("Empty or oversized selection")
    near,f=geometry(tuple(grid),device)
    z=F.normalize(keys.float(),dim=-1)
    sim=(z@z[ix].T).clamp(-1,1).masked_fill(~near[:,ix],-1)
    sim[ix]=-1
    best,target=sim.max(1)
    # Modest cosine floor. The actual weights depend on the receiver and its contributors.
    q=torch.as_tensor(weights,device=device,dtype=torch.float32)
    q=(q*n).clamp_min(1e-5).log().clamp(-3,3)
    w=torch.where(best>=.35,best.square()*(.5+torch.sigmoid(q)),0.)
    den=values.new_zeros((len(ix),n),dtype=torch.float32)
    den.scatter_(0,target[None,:],w[None,:])
    mass=den.sum(1,keepdim=True)
    den=den/mass.clamp_min(1e-6)
    support=mass[:,0]>0
    base=values[ix]
    delta=(den@values.float()-base.float())*support[:,None]
    cross=(f!=f[ix[target]]).float()
    local=den@torch.stack((best,q,(q-q[ix[target]]).abs(),cross),dim=1)
    cos,other,gap,temporal=local.unbind(1)
    norm=delta.norm(dim=1)/base.float().norm(dim=1).clamp_min(1e-6)
    features=torch.stack((torch.ones_like(cos),4*(cos-.65),q[ix],other-q[ix],gap,
                          2*temporal-1,mass[:,0].log1p(),norm),dim=1).clamp(-3,3)
    return Merge(base,delta,features,support)


def gate(features,coef):
    # Initial coefficient zero gives exactly the 1/4 constant-strength ablation.
    return .75*torch.sigmoid(features@coef-0.6931471805599453)


def apply(m,coef=None):
    strength=.25 if coef is None else gate(m.features,coef).unsqueeze(-1)
    return (m.base.float()+strength*m.residual).to(m.base.dtype)


def uncertainty(weights):
    """Normalized entropy of the question map, not confidence in an answer."""
    p=np.asarray(weights,dtype=np.float64)
    if p.ndim!=1 or len(p)<2 or p.min()<0 or not np.isfinite(p).all() or p.sum()==0:
        raise ValueError("Invalid attention")
    p=p/p.sum()
    return float(-(p*np.log(p.clip(min=1e-30))).sum()/np.log(len(p)))


def budget(weights,cutoff):
    if not 0<=cutoff<=1:
        raise ValueError("Invalid entropy threshold")
    return 208 if uncertainty(weights)>=cutoff else 144


def select(v,weights,k):
    from .local_probe import choose
    from .evidence import make_plan
    if k==K:
        return choose(v,weights)
    if k not in (144,208):
        raise ValueError("Unsupported R27 budget")
    return make_plan(v,weights,np.ones(512),(8,8,8),budget=k)
