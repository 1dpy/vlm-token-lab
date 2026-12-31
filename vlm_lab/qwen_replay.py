"""Single-image Qwen NF4 replay for R33 yes/no inference, batch size one.

All graphs are owned by one runner and called serially. No visual features or
prompt results are reused. Padded positions are to the right of the causal input.
"""
from time import perf_counter

import torch
from torch.nn import functional as F
from PIL import ImageOps

from .llava import capture
from .r33_base import prompt,answer,check
from .selective_evidence import response,select,forward,DEPTH,K

SIZE=320


def pad(x,n,axis):
    if x.shape[axis]>n:
        raise ValueError('Refusing to truncate input')
    return F.pad(x,(0,0)*(x.ndim-axis-1)+(0,n-x.shape[axis]))


class Replay:
    """Keep input and output storage private, including graph constants."""
    def __init__(self,fn,*values):
        self.fn=fn
        self.args=[a.contiguous().clone() for a in values]
        self.graph=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.fn(*self.args)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph,stream=stream):
            self.out=self.fn(*self.args)

    def __call__(self,*values):
        for x,y in zip(self.args,values,strict=True):
            check(x.shape==y.shape and x.dtype==y.dtype and x.device==y.device,'Graph input')
            x.copy_(y)
        self.graph.replay()
        return tuple(v.clone() for v in self.out)


def vision(net,grid):
    # Same fixed 32x32 patch ordering and window splits as native Qwen SDPA.
    rotary=net.rot_pos_emb(grid)
    index,offsets=net.get_window_index(grid)
    index=index.to(grid.device)
    reverse=torch.argsort(index)
    unit=net.spatial_merge_unit
    windows=torch.unique_consecutive(torch.tensor(offsets,dtype=torch.int32,device='cpu'))
    entire=torch.tensor([0,1024],dtype=torch.int32,device='cpu')
    def window(x):
        return x.reshape(256,unit,-1)[index].reshape(1024,-1)
    r=window(rotary)
    emb=torch.cat([r,r],dim=-1)
    pe=emb.cos(),emb.sin()
    def run(x):
        z=window(net.patch_embed(x))
        for i,block in enumerate(net.blocks):
            lengths=entire if i in net.fullatt_block_indexes else windows
            z=block(z,cu_seqlens=lengths,position_embeddings=pe)
        return (net.merger(z)[reverse],)
    return run


def merge(h,v,kept,r):
    """Same R33 arithmetic with a device-only mask for CUDA capture."""
    ids=torch.arange(256,device=h.device)
    xy=torch.stack([ids//16,ids%16],1)
    diff=(xy[:,None]-xy[kept][None]).abs()
    unit=F.normalize(v.float(),dim=1)
    sim=unit @ unit[kept].T
    rank=sim-.05*diff.float().square().sum(2)
    to=rank.masked_fill(diff.amax(2)>3,-torch.inf).argmax(1)
    removed=torch.ones_like(ids,dtype=torch.bool).index_fill_(0,kept,False)
    membership=(to[:,None]==torch.arange(K,device=h.device)[None]).float().T
    source=h.float()
    base=source[kept]
    cos=sim.gather(1,to[:,None]).flatten().clamp(0,1)
    support=removed & (r>=r.median()) & (cos>=.35)
    links=membership*(cos.square()*r*support)[None]
    mass=links.sum(1,keepdim=True)
    center=links@F.normalize(source,dim=1)
    alpha=(mass/(mass+r[kept,None]).clamp_min(1e-8)).clamp_max(.5)
    mixed=(1-alpha)*F.normalize(base,dim=1)+alpha*F.normalize(center,dim=1)
    y=F.normalize(mixed,dim=1)*base.norm(dim=1,keepdim=True)
    y=torch.where(mass>0,y,base)
    return y.to(h.dtype),torch.stack([support.sum(),(mass>0).sum()])


def stages(lm,z,pe,start,end):
    order=torch.arange(z.shape[1],device=z.device)
    for layer in lm.layers[start:end]:
        z=layer(z,attention_mask=None,position_ids=order[None],cache_position=order,
                position_embeddings=pe,use_cache=False)[0]
    return z


class QwenReplay:
    def __init__(self,m):
        self.m=m
        self.graphs={}
        self.build_ms={}
        self.first=None
        self.fallbacks=0

    def replay(self,name,builder,*inputs):
        if name not in self.graphs:
            torch.cuda.synchronize()
            start=perf_counter()
            self.graphs[name]=Replay(builder(),*inputs)
            torch.cuda.synchronize()
            self.build_ms[name]=1000*(perf_counter()-start)
        return self.graphs[name](*inputs)

    def encode(self,im):
        padded=ImageOps.pad(im,(448,448),color=(128,128,128))
        batch=self.m.proc.image_processor(images=[padded],min_pixels=448**2,max_pixels=448**2,return_tensors='pt')
        thw=batch.image_grid_thw
        check(thw.tolist()==[[1,32,32]],'Image shape')
        net=self.m.model.visual
        pixels=batch.pixel_values.cuda().to(net.dtype)
        v,=self.replay('vision',lambda:vision(net,thw.cuda()),pixels)
        return v,thw

    def compact(self,first):
        lm=self.m.lm
        def run(h,c,s,v,r):
            kept=select(r)
            idx=torch.arange(SIZE,device=h.device)
            take=torch.cat((idx[:first],kept+first,idx[first+256:]))
            z=h.index_select(1,take)
            y,counts=merge(h[0,first:first+256],v,kept,r)
            z[0,first:first+K]=y
            pe=tuple(t.index_select(2,take) for t in (c,s))
            return stages(lm,z,pe,DEPTH,36),kept,counts
        return run

    @torch.inference_mode()
    def run(self,im,stem,short):
        from .r33_base import full
        m=self.m
        visual=self.encode(im)
        x,pos,first,span=prompt(m,visual,stem)
        n=x.shape[1]
        if n>SIZE or self.first not in (None,first):
            self.fallbacks+=1
            if short:
                return forward(m,visual,stem,('selective',))['selective']
            return dict(z=full(m,visual,stem))
        self.first=first
        lm=m.lm
        pe=lm.rotary_emb(x,pos)
        inputs=(pad(x,SIZE,1),*(pad(t,SIZE,2) for t in pe))
        def dense(x,c,s):
            return (stages(lm,x,(c,s),0,36),)
        if not short:
            z,=self.replay('dense',lambda:dense,*inputs)
            out={}
        else:
            attn=lm.layers[DEPTH-1].self_attn
            def early(x,c,s):
                with capture(attn.q_proj,attn.k_proj) as raw:
                    h=stages(lm,x,(c,s),0,DEPTH)
                return h,raw[attn.q_proj],raw[attn.k_proj]
            h,q,k=self.replay('early',lambda:early,*inputs)
            # Keep the variable question span outside the fixed graphs. Exactly
            # the original words participate in the attention reductions.
            r=response(attn,q[:,:n],k[:,:n],pe,first,span)
            z,kept,counts=self.replay('compact',lambda:self.compact(first),h,*inputs[1:],visual[0],r)
            n-=256-K
            out=dict(idx=kept.tolist(),counts=counts.tolist())
        logits=m.net.lm_head(lm.norm(z[:,n-1:n]))[0,0]
        out['z']=answer(m.proc.tokenizer,logits)
        return out
