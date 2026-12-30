"""Answer supervision at fixed R28 positions. No ground truth or question ID at inference."""
import numpy as np
import torch
from torch.nn import functional as F

from .r27_cache import prompt
from .retention import indices, positions, relevance, suffix


def masks(tok, ids, span, stem, options):
    text=tok.decode(ids[span],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    clean=prompt(stem,options)[0]
    enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
    if clean not in text or enc.input_ids!=ids[span].tolist():
        raise ValueError("Cannot align options")
    stop=text.index(clean)+len(stem)
    start,end=np.asarray(enc.offset_mapping).T
    weights=[]
    cursor=stop
    for o in options:
        cursor+=4  # newline, letter, full stop and space
        mask=(end>cursor)&(start<cursor+len(o))
        if not mask.any() or not o.strip():
            raise ValueError("Empty candidate")
        weights.append(mask/mask.sum())
        cursor+=len(o)
    return int((start<stop).sum()),torch.as_tensor(np.array(weights),device=ids.device,dtype=torch.float32)


def attention(net,x,cols,span):
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb,repeat_kv
    lm=net.model.text_model
    layer=lm.layers[5]
    attn=layer.self_attn
    h=layer.input_layernorm(x)
    def heads(t):
        return t.reshape(1,x.shape[1],-1,attn.head_dim).transpose(1,2)
    pos=torch.arange(x.shape[1],device=x.device)[None]
    q,k=apply_rotary_pos_emb(heads(attn.q_proj(h)),heads(attn.k_proj(h)),*lm.rotary_emb(x,pos))
    k=repeat_kv(k[:,:,cols],attn.num_key_value_groups)
    return ((q[:,:,span] @ k.transpose(-1,-2))*attn.scaling).float().softmax(-1)


def readout(engine,x,cols,kept,letters):
    from .replay_kernels import Graph
    from .replay_runner import pad_right
    pos=indices(cols,kept)
    x=x.index_select(1,pos)
    n=len(pos)
    size=next((k for k in (320,352,384,416,448) if n<=k),None)
    if size is None:
        h=suffix(engine.net,x,pos[None])
    else:
        args=(pad_right(x,size),F.pad(pos[None],(0,size-n)))
        key=("retain5",size)
        if key not in engine.graphs:
            engine.graphs[key]=Graph(lambda u,p:suffix(engine.net,u,p),*args)
        h=engine.graphs[key](*args)
    codes=[engine.tok.encode(" "+c,add_special_tokens=False) for c in letters]
    if any(len(c)!=1 for c in codes):
        raise ValueError("Single-token choices required")
    logits=engine.net.lm_head(h[:,n-1:n])[0,0,[c[0] for c in codes]].float()
    return h,logits


def extract(engine,v,t,stem,options,controls=True):
    """Same prefix, grid, suffix and logits as retain. Option features have shared weights."""
    if len(options)!=3:
        raise ValueError("Three options required")
    text,letters=prompt(stem,options)
    ids,span=engine.prompt(text,t)
    nw,w=masks(engine.tok,ids,span,stem,options)
    if 640<=len(ids)<=768:
        x,cols=engine.hidden(ids,v,5,768)
    else:
        from .replay_kernels import language
        cols=ids==engine.image_id
        h=engine.net.model.text_model.embed_tokens(ids[None])
        h[0,cols]=v
        x=language(engine.net,h,5)
    a=attention(engine.net,x,cols,span)
    kept=positions(relevance(a[0,:,:nw].mean(0).cpu().numpy()),"region")
    h,base=readout(engine,x,cols,kept,letters)
    z=h[0,span.start-336:span.stop-336].float()
    context=w @ z
    # Within each head, separately integrate retained and removed locations.
    # Motion is a local appearance difference, not an optical-flow estimate.
    patch=F.normalize(v.float().reshape(8,64,-1),dim=-1)
    diff=(1-(patch[1:]*patch[:-1]).sum(-1)).clamp(0,2)
    change=.5*(torch.cat([diff[:1],diff])+torch.cat([diff,diff[-1:]])).flatten()
    opt=(w @ a[0]).transpose(0,1)
    question=a[0,:,:nw].mean(1)
    mask=torch.zeros(512,device=v.device)
    mask[kept]=1
    regions=torch.stack([mask,1-mask],1)
    stats=torch.stack([opt,(opt*question).sqrt(),opt*change,opt.square()],2)
    features=(stats @ regions).reshape(3,-1,2)
    parts=dict(base=base[:,None],context=context,kept=features[:,:,0],omitted=features[:,:,1])
    if controls:
        parts["text"]=w @ engine.net.model.text_model.embed_tokens(ids[span]).float()
    lengths=[r.shape[-1] for r in parts.values()]
    values=torch.cat(list(parts.values()),1).cpu().numpy()
    fields=dict(zip(parts,np.split(values,np.cumsum(lengths)[:-1],axis=1),strict=True))
    fields["base"]=fields["base"].ravel()
    return fields,(ids,span,letters,x,cols,a.mean((0,1,2)),kept)
