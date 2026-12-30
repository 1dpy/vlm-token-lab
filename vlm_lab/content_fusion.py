"""R32: option-specific content from kept locations and a missing-region residual."""
import numpy as np
import torch
from torch.nn import functional as F
from .correctness import attention,masks
from .r27_cache import prompt
from .replay_kernels import Graph,language
from .replay_runner import pad_right
from .retention import positions,relevance,suffix,TILES

PARTS={'stats':('context','kept','omitted'),
       'kept':('context','kept','content'),
       'mass':('context','kept','omitted','content'),
       'fusion':('context','kept','omitted','content','residual')}
METHODS=('full','drop',*PARTS)


def select(words):
    if words.shape[1]==512:
        return positions(relevance(words),'region')
    if words.ndim!=2 or words.shape[1]!=64 or not len(words):
        raise ValueError('Expected 64 or 512 locations')
    w=words.astype(np.float64)
    votes=np.log1p(w/w.mean(1,keepdims=True))
    z=.5*(votes.mean(0)+votes.max(0))
    tiles=TILES[0]
    anchors=tiles[np.arange(16),z[tiles].argmax(1)]
    left=np.setdiff1d(np.arange(64),anchors)
    return sorted(anchors.tolist()+left[np.argsort(-z[left],kind='stable')[:6]].tolist())


def summarize(v,a,nw,w,mask,context,mode):
    # The common prefix observed the whole input. 'kept' restricts only the new readout.
    n=len(v)
    opt=(w @ a).transpose(0,1)
    question=a[:,:nw].mean(1)
    joint=(opt*question).sqrt()
    patch=F.normalize(v.float(),dim=-1)
    terms=[opt,joint]
    if n==512:
        x=patch.reshape(8,64,-1)
        diff=(1-(x[1:]*x[:-1]).sum(-1)).clamp(0,2)
        change=.5*(torch.cat([diff[:1],diff])+torch.cat([diff,diff[-1:]])).flatten()
        terms.append(opt*change)
    stats=torch.stack(terms+[opt.square()],2)
    regions=torch.stack([mask,1-mask],1)
    features=(stats @ regions).reshape(len(w),-1,2)
    data=dict(context=context,kept=features[:,:,0])
    if mode!='kept':
        data['omitted']=features[:,:,1]
    if mode!='stats':
        # Normalize joint attention separately in each region. Use the early
        # connector features so the late text context cannot enter the values.
        importance=joint.mean(1)
        def pool(region):
            p=importance*region
            return (p/p.sum(-1,keepdim=True).clamp_min(1e-12)) @ patch
        retained=pool(mask)
        data['content']=context*retained
        if mode=='fusion':
            data['residual']=context*(pool(1-mask)-retained)
    return data


def read(engine,x,cols,kept,letters):
    use=~cols
    use[torch.where(cols)[0][kept]]=True
    pos=torch.where(use)[0]
    z=x.index_select(1,pos)
    n=len(pos)
    sizes=(96,128,160) if len(kept)==22 else (320,352,384,416,448)
    size=next((s for s in sizes if n<=s),None)
    if size:
        args=pad_right(z,size),F.pad(pos[None],(0,size-n))
        key=('retain5',size)
        if key not in engine.graphs:
            engine.graphs[key]=Graph(lambda u,p:suffix(engine.net,u,p),*args)
        h=engine.graphs[key](*args)
    else:
        h=suffix(engine.net,z,pos[None])
    codes=[engine.tok.encode(' '+s,add_special_tokens=False) for s in letters]
    if any(len(c)!=1 for c in codes):
        raise ValueError('Expected single letter ids')
    logits=engine.net.lm_head(h[:,n-1:n])[0,0,[c[0] for c in codes]].float()
    return h,logits


def extract(engine,v,t,stem,options,mode='fusion'):
    text,letters=prompt(stem,options)
    ids,span=engine.prompt(text,t)
    if mode=='full':
        return dict(base=np.array(engine.predict(engine.inputs(ids,v,list(range(len(v)))),letters)[1])),None
    nw,w=masks(engine.tok,ids,span,stem,options)
    if 640<=len(ids)<=768 or len(v)==64 and len(ids)<=160:
        x,cols=engine.hidden(ids,v,5,768 if len(v)==512 else 160)
    else:
        cols=ids==engine.image_id
        h=engine.net.model.text_model.embed_tokens(ids[None])
        h[0,cols]=v
        x=language(engine.net,h,5)
    a=attention(engine.net,x,cols,span)[0]
    kept=select(a[:,:nw].mean(0).cpu().numpy())
    h,base=read(engine,x,cols,kept,letters)
    if mode=='drop':
        return dict(base=base.cpu().numpy()),kept
    offset=len(v)-len(kept)
    context=w @ h[0,span.start-offset:span.stop-offset].float()
    mask=torch.zeros(len(v),device=v.device)
    mask[kept]=1
    fields=summarize(v,a,nw,w,mask,context,mode)
    table={'base':base[:,None],**fields}
    values=torch.cat(list(table.values()),1).cpu().numpy()
    cols=np.cumsum([z.shape[1] for z in table.values()])[:-1]
    out=dict(zip(table,np.split(values,cols,axis=1),strict=True))
    out['base']=out['base'].ravel()
    return out,kept
