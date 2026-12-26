"""Matched feature pooling and text-to-vision attention mass controls."""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

from .detail import DetailGuide
from .detail_head import CELLS, GRID, DetailRunner, probability
from .evidence import Plan

MODES=("full","drop","strict","pool","zero","uniform","local")
BIASED=("zero","uniform","local")
_IDS=np.arange(CELLS)
_DISTANCE=np.maximum(abs(_IDS[:,None]//GRID-_IDS//GRID),abs(_IDS[:,None]%GRID-_IDS%GRID))


def expanded(visual,kept,area,response):
    """A source casts a single weighted vote. Row/column ties use grid order."""
    if (len(kept)==0 or kept!=sorted(set(kept)) or min(kept)<0 or max(kept)>=CELLS
            or np.shape(area)!=(CELLS,) or np.shape(response)!=(CELLS,)
            or visual.ndim!=2 or len(visual)!=CELLS):
        raise ValueError("Bad source geometry")
    z=F.normalize(visual.detach().float(),dim=-1)
    cosine=(z@z.T).clamp(-1,1).cpu().numpy()[:,kept]
    delta=np.abs(response[:,None]-response[kept])
    if not np.isfinite(cosine).all() or not np.isfinite(delta).all() or not np.isfinite(area).all():
        raise ValueError("Nonfinite fusion inputs")
    distance=_DISTANCE[:,kept]
    permitted=((distance>0)&(distance<=2)&(cosine>=.35)&(delta<=1.5)&
               (area[:,None]>0)&(area[kept]>0))
    permitted[kept]=False
    score=np.where(permitted,cosine.astype(float)**2*np.exp(-delta/1.5)/np.maximum(distance,1),0.)
    best=score.argmax(1)
    sources=np.flatnonzero(permitted.any(1)).tolist()
    links=[(i,kept[best[i]],float(score[i,best[i]])) for i in sources]
    sim=[float(cosine[i,best[i]]) for i in sources]
    return links,sim


def mass(kept,links):
    slots={k:i for i,k in enumerate(kept)}
    result=np.ones(len(slots),dtype=np.float64)
    used=set()
    for src,dst,weight in links:
        if (src in used or src in slots or dst not in slots or not 0<weight<=1.00001
                or not 0<=src<CELLS):
            raise ValueError("Invalid or duplicate source")
        result[slots[dst]]+=weight
        used.add(src)
    return result


def offsets(mode,masses):
    if not np.isfinite(masses).all() or min(masses)<1:
        raise ValueError("Invalid masses")
    if mode=="zero":
        return np.zeros_like(masses)
    if mode=="uniform":
        return np.full(len(masses),np.log(np.mean(masses)))
    if mode=="local":
        return np.log(masses)
    raise ValueError(mode)


def mask(bias,first,length,past=0):
    """Causal [1,1,new,total] mask. Image/prefix queries never see the bias."""
    if (bias.ndim!=1 or not bias.is_floating_point() or first<0 or first+len(bias)>past+length
            or past<0 or length<1):
        raise ValueError("Bad causal dimensions")
    end=first+len(bias)
    result=bias.new_zeros(length,past+length)
    if length>1:
        result.masked_fill_(torch.ones_like(result,dtype=torch.bool).triu(1+past),-torch.inf)
    result[max(0,end-past):,first:end]=bias
    return result[None,None]


class FusionRunner(DetailRunner):
    """Use LLaVA's unchanged masked SDPA path only in the post-compression layers."""
    bias=None

    def run(self,*args,**kwargs):
        self.bias=None
        try:
            return super().run(*args,**kwargs)
        finally:
            self.bias=None

    def step(self,x,cache,pos,start=0,end=32):
        if self.bias is None or end<=4:
            return super().step(x,cache,pos,start,end)
        # Prefill starts at layer five. Each later single-token decoding step
        # starts at layer one, with the previous compact KV cache in every layer.
        past=0 if start==4 else cache.layers[4].keys.size(-2)
        bias=self.bias.to(device=x.device,dtype=x.dtype)
        am=mask(bias,self.first,x.size(1),past)
        rope=self.lm.rotary_emb(x,pos[None])
        for i in range(start,end):
            x=self.lm.layers[i](x,attention_mask=am if i>=4 else None,position_ids=pos[None],
                                position_embeddings=rope,past_key_values=cache,use_cache=True)
        return x


@dataclass
class FusionGuide:
    neutral: np.ndarray
    runner: FusionRunner
    mode: str
    weights: list | None = None
    loc: np.ndarray | None = None

    def select(self,visual,question,k):
        if self.mode not in MODES[1:]:
            raise ValueError("Unsupported fusion treatment")
        area=self.runner.area
        p=self.loc if self.loc is not None else probability(self.runner.maps,area,self.weights)
        rule=DetailGuide(self.neutral,area,"guard" if self.mode=="strict" else "drop",p)
        plan=rule.select(visual,question,k)
        self.reserved=rule.reserved
        self.cosines=[s for a,b,s in plan.links]
        links=plan.links
        if self.mode not in ("drop","strict"):
            links,self.cosines=expanded(visual,plan.kept,area,plan.response)
        self.masses=mass(plan.kept,links)
        self.runner.bias=None
        if self.mode in BIASED:
            self.runner.bias=torch.as_tensor(offsets(self.mode,self.masses),device=visual.device)
        return Plan(plan.kept,plan.swaps,links,plan.response,plan.score)
