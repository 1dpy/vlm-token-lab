"""R33: fixed-budget evidence routing for a 16 by 16 Qwen image grid."""
import torch
from torch.nn import functional as F
from .llava import capture
from .r33_base import prompt,answer,check

ARMS=('uniform','drop','mean','selective')
K=32
DEPTH=4


def response(attn,q,k,rope,first,span):
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb,repeat_kv
    def heads(x):
        return x.view(1,x.shape[1],-1,attn.head_dim).transpose(1,2)
    q,k=apply_multimodal_rotary_pos_emb(heads(q),heads(k),*rope,attn.rope_scaling['mrope_section'])
    k=repeat_kv(k[:,:,first:first+256],attn.num_key_value_groups)
    prob=((q[:,:,span] @ k.transpose(-1,-2))*attn.scaling).float().softmax(-1)
    words=(256*prob.mean((0,1))).log1p()
    return .5*(words.mean(0)+words.amax(0))


def select(r):
    if r.shape!=(256,):
        raise ValueError('Expected 256 locations')
    tiles=torch.arange(256,device=r.device).view(4,4,4,4).transpose(1,2).reshape(16,16)
    fixed=tiles.gather(1,r[tiles].argmax(1,keepdim=True)).flatten()
    rest=r.index_fill(0,fixed,-torch.inf).argsort(descending=True,stable=True)[:16]
    return torch.cat([fixed,rest]).sort().values


def uniform(device):
    # Centers of 4 by 2 blocks, alternating the center rounding along the grid.
    k=torch.arange(K,device=device)
    return ((4*(k//8)+1+k%2)*16+2*(k%8)+(k//8)%2).sort().values


def fuse(h,v,kept,r,selective):
    """Return one state per fixed receiver. No generated answers or metadata enter routing."""
    ids=torch.arange(256,device=h.device)
    xy=torch.stack([ids//16,ids%16],1)
    diff=(xy[:,None]-xy[kept][None]).abs()
    unit=F.normalize(v.float(),dim=1)
    sim=unit @ unit[kept].T
    rank=sim-.05*diff.float().square().sum(2)
    to=rank.masked_fill(diff.amax(2)>3,-torch.inf).argmax(1)
    # At least one anchor exists in every 4x4 block, so every cell has a receiver.
    removed=torch.ones_like(ids,dtype=torch.bool)
    removed[kept]=False
    membership=(to[:,None]==torch.arange(K,device=h.device)[None]).float().T
    source=h.float()
    base=source[kept]
    if selective:
        cos=sim.gather(1,to[:,None]).flatten().clamp(0,1)
        support=removed & (r>=r.median()) & (cos>=.35)
        weight=cos.square()*r*support
        links=membership*weight[None]
        mass=links.sum(1,keepdim=True)
        center=links@F.normalize(source,dim=1)
        amount=mass/(mass+r[kept,None]).clamp_min(1e-8)
        # Keep at least half of the receiver direction and preserve its norm.
        alpha=amount.clamp_max(.5)
        mixed=(1-alpha)*F.normalize(base,dim=1)+alpha*F.normalize(center,dim=1)
        y=F.normalize(mixed,dim=1)*base.norm(dim=1,keepdim=True)
        y=torch.where(mass>0,y,base)
    else:
        support=removed
        links=membership*removed[None]
        mass=links.sum(1,keepdim=True)
        y=(base+links@source)/(1+mass)
    counts=torch.stack([support.sum(),(mass>0).sum()])
    return y.to(h.dtype),counts


def forward(m,visual,stem,arms=ARMS,parity=False):
    x,pos,first,span=prompt(m,visual,stem)
    seq=torch.arange(x.shape[1],device=x.device)
    rope=m.lm.rotary_emb(x,pos)
    def steps(z,pe,start,end):
        order=seq[:z.shape[1]]
        for layer in m.lm.layers[start:end]:
            z=layer(z,attention_mask=None,position_ids=order[None],cache_position=order,
                    position_embeddings=pe,use_cache=False)[0]
        return z
    def logits(z):
        return answer(m.proc.tokenizer,m.net.lm_head(m.lm.norm(z[:,-1:]))[0,0])
    if arms==('uniform',):
        h=steps(x,rope,0,DEPTH)
    else:
        attn=m.lm.layers[DEPTH-1].self_attn
        with capture(attn.q_proj,attn.k_proj) as raw:
            h=steps(x,rope,0,DEPTH)
        r=response(attn,raw[attn.q_proj],raw[attn.k_proj],rope,first,span)
        selected=select(r)
    scores={}
    if parity:
        from .r33_base import full
        check(logits(steps(h,rope,DEPTH,36))==full(m,visual,stem),'Full forward mismatch')
    for arm in arms:
        check(arm in ARMS,'Unknown branch')
        kept=uniform(h.device) if arm=='uniform' else selected
        take=torch.cat([seq[:first],kept+first,seq[first+256:]])
        z=h.index_select(1,take)
        if arm in ('mean','selective'):
            y,counts=fuse(h[0,first:first+256],visual[0],kept,r,arm=='selective')
            z[0,first:first+K]=y
        else:
            counts=None
        pe=tuple(t.index_select(2,take) for t in rope)
        out=logits(steps(z,pe,DEPTH,36))
        scores[arm]=dict(z=out,idx=kept.tolist(),counts=counts.tolist() if counts is not None else [0,0])
    return scores
