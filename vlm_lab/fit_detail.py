"""Fit one linear localization readout from annotated rectangles, never from answers."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .benchmark import read,save
from .detail_data import FOLDER,N_FIT,N_HOLD
from .detail_head import DetailRunner, FEATURES, CELLS, visible_area
from .diagnostics import overlap
from .gqa import ROOT
from .policy import Policy


def manifest(pairs):
    return [dict(image=p["image"],sha256=p["sha256"],qids=[q["qid"] for q in p["items"]])
            for p in pairs]


def check_split(prior, fit, hold):
    groups = [(prior,152),(fit,N_FIT),(hold,N_HOLD)]
    for group,n in groups:
        if len(group)!=n or any(len(x["items"])!=2 for x in group):
            raise ValueError("Missing sources or questions")
    for group,name in ((fit,"fit"),(hold,"hold")):
        if any(x["split"]!=name for x in group):
            raise ValueError("Invalid split")
    for key in ("image","sha256"):
        left,middle,right=({p[key] for p in group} for group,n in groups)
        if left&middle or left&right or middle&right or len(middle)!=N_FIT or len(right)!=N_HOLD:
            raise ValueError("Image overlap in "+key)


def image_for(p,folder=FOLDER):
    file=folder/(p["image"]+".jpg")
    if hashlib.sha256(file.read_bytes()).hexdigest()!=p["sha256"]:
        raise RuntimeError("Image checksum mismatch")
    with Image.open(file) as im:
        return im.convert("RGB")


def objective(x,y,area,w):
    z=x@w
    log_prior=area.clamp_min(1e-12).log()
    logp=F.log_softmax(z+log_prior,-1)
    spatial=-(y*logp).sum(-1).mean()
    other=y.view(-1,2,CELLS).flip(1).reshape_as(y)
    margin=((y-other)*z).sum(-1)
    return spatial+.5*F.softplus(1.-margin).mean()+.025*w.square().sum()


def optimize(x,y,area):
    if (x.shape!=(len(y),CELLS,FEATURES) or len(y)%2 or y.shape!=area.shape or
            not torch.isfinite(x).all() or not torch.isfinite(y).all() or
            (y<0).any() or not torch.allclose(y.sum(1),torch.ones_like(y[:,0]),atol=1e-5)):
        raise ValueError("Invalid paired targets")
    w=torch.zeros(FEATURES,dtype=x.dtype,requires_grad=True)
    opt=torch.optim.LBFGS([w],max_iter=60,line_search_fn="strong_wolfe",tolerance_change=1e-8)
    losses=[]
    def step():
        opt.zero_grad()
        loss=objective(x,y,area,w)
        loss.backward()
        losses.append(loss.item())
        return loss
    opt.step(step)
    final=objective(x,y,area,w.detach()).item()
    if not np.isfinite(final) or final>losses[0]:
        raise RuntimeError("Fit failed")
    return w.detach(),dict(initial=losses[0],final=final,evaluations=len(losses))


def run(out):
    fit=read(FOLDER/"fit.json")
    if len(fit)!=N_FIT or any(p["split"]!="fit" for p in fit):
        raise ValueError("Requires only the designated fitting images")
    cfg=Policy(**read(Path("examples/gqa/design.json"))["config"])
    torch.set_num_threads(4)
    runner=DetailRunner()
    x,y,area=[],[],[]
    for i,pair in enumerate(fit):
        image=image_for(pair)
        for item in pair["items"]:
            _,features=runner.extract(image,item["question"],cfg)
            labels=overlap(item["box"],*image.size)
            if not np.isfinite(labels).all() or labels.sum()<=0:
                raise ValueError("Box does not intersect the grid")
            x.append(features.cpu())
            y.append(labels/labels.sum())
            area.append(visible_area(image.size))
        if (i+1)%8==0:
            print(i+1,"of",len(fit),flush=True)
    del runner
    w,report=optimize(torch.stack(x),torch.tensor(np.stack(y),dtype=torch.float32),
                      torch.tensor(np.stack(area),dtype=torch.float32))
    out.parent.mkdir(exist_ok=True,parents=True)
    save(out,dict(config=vars(cfg),weights=w.tolist(),fit=manifest(fit),loss=report))
    print(report,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("runs/detail/head.json"))
    run(parser.parse_args().out)
