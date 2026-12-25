"""Conserve a quarter of a question's budget for a learned localization map."""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .detail_head import probability, CELLS, GRID
from .evidence import Plan, Settings, make_plan

MODES=("full","joint","content","guard","other","drop")
_INDEX = np.arange(CELLS)
_X,_Y=_INDEX%GRID,_INDEX//GRID
_NEAR=np.maximum(abs(_X[:,None]-_X),abs(_Y[:,None]-_Y))==1


def protect(kept, scores, area, p=None):
    """Retain existing positions in score order after admitting the reserved set."""
    k=len(kept)
    if (not 0<k<=CELLS or len(set(kept))!=k or min(kept)<0 or max(kept)>=CELLS or
            np.shape(scores)!=(CELLS,) or np.shape(area)!=(CELLS,)
            or not np.isfinite(scores).all() or not np.isfinite(area).all()
            or min(area)<0 or max(area)<=0):
        raise ValueError("Invalid initial mask or content geometry")
    valid = area>0
    reserved=[]
    if p is not None:
        if np.shape(p)!=(CELLS,) or min(p)<0 or not np.isfinite(p).all() or sum(p)<=0:
            raise ValueError("Invalid localization field")
        v=np.where(valid,p,0).reshape(GRID,GRID)
        # Fixed 3x3 box average, with zeros in the padded area and outside the grid.
        b=np.pad(v,1)
        smooth=sum(b[i:i+GRID,j:j+GRID] for i in range(3) for j in range(3))/9
        order=np.argsort(-(.5*v+.5*smooth).ravel(),kind="stable")
        reserved=order[valid[order]][:k//4].tolist()
    initial=np.zeros(CELLS,dtype=bool)
    initial[kept]=True
    mandatory=np.zeros(CELLS,dtype=bool)
    mandatory[reserved]=True
    # Sort by visible area presence, reserved membership, initial membership,
    # original question score and finally by grid index.
    priority=np.lexsort((_INDEX,-scores,~initial,~mandatory,~valid))
    return sorted(priority[:k].tolist()),reserved


def relink(visual, plan, kept, area):
    """Same cosine, local-neighborhood and response veto as the original image rule."""
    cfg=Settings()
    z=F.normalize(visual.detach().float(),dim=1)
    sim=(z@z.T).cpu().numpy()[:,kept]
    if not np.isfinite(sim).all():
        raise ValueError("Invalid cosine similarity")
    diff=abs(plan.response[:,None]-plan.response[kept])
    good=(_NEAR[:,kept] & (area[:,None]>0) & (area[kept]>0) &
          (sim>=cfg.similarity) & (diff<=cfg.merge_gap))
    good[kept]=False
    values=np.where(good,sim,-1.)
    rows=np.flatnonzero(good.any(1)).tolist()
    dest=values.argmax(1)
    return [(i,kept[dest[i]],float(values[i,dest[i]])) for i in rows]


@dataclass
class DetailGuide:
    neutral: np.ndarray
    area: np.ndarray
    mode: str
    loc: np.ndarray | None = None
    reserved: list | None = None

    def select(self,visual,question,k):
        if self.mode not in MODES[1:]:
            raise ValueError("Unsupported method")
        plan=make_plan(visual,question.detach().cpu().numpy(),self.neutral,(1,GRID,GRID),budget=k)
        self.reserved=[]
        if self.mode=="joint":
            return plan
        if self.mode!="content" and self.loc is None:
            raise ValueError("A localization map is required")
        new,self.reserved=protect(plan.kept,plan.score,self.area,
                                  None if self.mode=="content" else self.loc)
        links=[] if self.mode=="drop" else relink(visual,plan,new,self.area)
        # Report only the original pair replacements that still survive in the final set.
        mask=set(new)
        swaps=[(a,b,c) for a,b,c in plan.swaps if a in mask and b in mask and c not in mask]
        return Plan(new,swaps,links,plan.response,plan.score)


class LiveGuide(DetailGuide):
    """For a single live question, use the maps from this very forward pass."""
    def __init__(self,neutral,runner,weights):
        super().__init__(neutral,None,"guard")
        self.runner,self.weights=runner,weights

    def select(self,visual,question,k):
        self.area=self.runner.area
        self.loc=probability(self.runner.maps,self.area,self.weights)
        return super().select(visual,question,k)
