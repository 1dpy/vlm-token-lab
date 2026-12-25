"""Question-localization features taken from LLaVA's existing first four layers."""
import numpy as np
import torch
from transformers.models.llama.modeling_llama import rotate_half

from .llava import Runner, capture

GRID, CELLS, FEATURES = 24,576,256


def visible_area(size):
    """Fraction of each grid cell occupied by real pixels, given llava.square."""
    side = max(size)
    if min(size)<=0:
        raise ValueError("Empty image")
    def axis(length):
        offset = (side-length)//2
        left = np.arange(GRID)*side/GRID
        right = (np.arange(GRID)+1)*side/GRID
        return (np.minimum(right,offset+length)-np.maximum(left,offset)).clip(min=0)*GRID/side
    return np.outer(axis(size[1]),axis(size[0])).reshape(-1).clip(0,1)


def normalize(maps, area):
    """Log-transform and standardize each head on one image, with partial edges."""
    if maps.shape != (CELLS,FEATURES) or area.shape != (CELLS,):
        raise ValueError("Wrong map dimensions")
    x = (maps.float()+.1/CELLS).log()
    w = area.float().view(-1,1)
    w = w/w.sum().clamp_min(1e-8)
    centered = x-(w*x).sum(0)
    denom = (w*centered.square()).sum(0).clamp_min(.01).sqrt()
    return (centered/denom).clamp(-4,4)


def probability(features, area, weights):
    if features.shape != (CELLS,FEATURES) or len(weights)!=FEATURES or len(area)!=CELLS:
        raise ValueError("Invalid localization inputs")
    w = torch.as_tensor(weights,dtype=features.dtype,device=features.device)
    z = (features@w).float().cpu().numpy().astype(np.float64)
    count = np.asarray(area,dtype=np.float64)
    p = np.exp(z-z.max())*count
    if not np.isfinite(p).all() or p.min()<0 or p.sum()<=0:
        raise ValueError("Invalid evidence map")
    return p/p.sum()


class DetailRunner(Runner):
    """Read existing RoPE keys before sequence selection. No new model prefill."""
    collect = False
    maps = None

    def prepare(self,image,question):
        args=super().prepare(image,question)
        self.first,self.span=args[2:]
        self.area=visible_area(image.size)
        self.maps=None
        return args

    def step(self,x,cache,pos,start=0,end=32):
        if not (self.collect and start==0 and end==4):
            return super().step(x,cache,pos,start,end)
        modules=[b.self_attn.q_proj for b in self.lm.layers[:4]]
        with capture(*modules) as saved:
            h=super().step(x,cache,pos,start,end)
        cos,sin=self.lm.rotary_emb(h,pos[self.span][None])
        maps=[]
        for i,proj in enumerate(modules):
            keys=cache.layers[i].keys[:,:,self.first:self.first+CELLS]
            heads=keys.size(1)
            d=keys.size(-1)
            raw=saved[proj][:,self.span].reshape(1,-1,heads,d).transpose(1,2)
            q=raw*cos[:,None]+rotate_half(raw)*sin[:,None]
            a=((q@keys.transpose(-1,-2))*(d**-.5)).float().softmax(-1)[0]
            maps.extend((a.mean(1),a.amax(1)))
        stacked=torch.cat(maps).T.contiguous()
        area=torch.as_tensor(self.area,device=h.device,dtype=torch.float32)
        self.maps=normalize(stacked,area)
        return h

    def extract(self,image,text,cfg):
        if cfg.depth!=4:
            raise ValueError("Expected four shallow layers")
        self.collect=True
        try:
            score=self.run(image,text,"adaptive",cfg,score_only=True)
            if self.maps is None:
                raise RuntimeError("Shallow heads were not collected")
            return score,self.maps
        finally:
            self.collect=False
