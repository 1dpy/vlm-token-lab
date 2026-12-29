"""Transfer the frozen video gate to LLaVA without fitting on images."""
import json
from pathlib import Path
from hashlib import sha256
import torch
from PIL import Image
from .r27_data import ROOT,OUT,dump,key,N_IMAGE
from .adaptive_merge import describe,apply,gate
from .r27_study import policy,freeze
from .llava import Runner,capture,rotate_half,DynamicCache,shrink,PATCHES
from .policy import Policy,question_score,select,merge
from .delayed import delayed,CUT
from .benchmark import clean

METHODS=("full","drop","legacy","constant","learned")


def finish(r,x,pos,early,keep,next_pos):
    cache=DynamicCache(config=r.lm.config)
    for i in range(CUT):
        layer=early.layers[i]
        cache.update(layer.keys,layer.values,i)
    if keep is not None:
        shrink(cache,pos,CUT)
    hidden=r.step(x,cache,pos,start=CUT)
    generated=[]
    for j in range(6):
        if j:
            hidden=r.step(r.lm.embed_tokens(token),cache,pos.new_tensor([next_pos+j-1]))
        token=r.net.lm_head(r.lm.norm(hidden[:,-1:])).argmax(-1)
        generated.append(token.item())
        if generated[-1]==r.proc.tokenizer.eos_token_id:
            break
    return generated


def compare(r,image,question,cfg,coef):
    ids,pixels,first,qrows=r.prepare(image,question)
    features,sal,_=r.vision(pixels,True)
    raw=features[1:]
    projected=r.model.multi_modal_projector(raw[None])
    tokens=r.lm.embed_tokens(ids)
    end=first+PATCHES
    x=torch.cat((tokens[:,:first],projected,tokens[:,end:]),1)
    prefix=DynamicCache(config=r.lm.config)
    pos=torch.arange(x.size(1),device=x.device)
    attn=r.lm.layers[cfg.depth-1].self_attn
    with capture(attn.q_proj) as saved:
        x=r.step(x,prefix,pos,end=cfg.depth)
    query=saved[attn.q_proj][:,qrows].reshape(1,-1,32,attn.head_dim).transpose(1,2)
    cos,sin=r.lm.rotary_emb(x,pos[qrows][None])
    query=query*cos[:,None]+rotate_half(query)*sin[:,None]
    scores=question_score(query,prefix.layers[cfg.depth-1].keys[:,:,first:end],sal,cfg)
    kept=select(scores,cfg)
    x=r.step(x,prefix,pos,start=cfg.depth,end=CUT)
    short=torch.cat((pos[:first],first+kept,pos[end:]))
    hidden=x[0,first:end]
    m=describe(hidden,raw,kept,scores,(1,24,24))
    strength=gate(m.features,coef)[m.support]
    values=dict(drop=m.base,legacy=merge(hidden,raw,kept,cfg)[0],
                constant=apply(m),learned=apply(m,coef))
    outputs=dict(full=finish(r,x,pos,prefix,None,len(pos)))
    for name,v in values.items():
        part=x.index_select(1,short)
        part[0,first:first+len(kept)]=v
        outputs[name]=finish(r,part,short,prefix,kept,len(pos))
    return outputs,kept.tolist(),[len(strength),float(strength.mean()) if len(strength) else 0.]


@torch.inference_mode()
def run():
    from .sealed import prior,read,ROOT as gqa
    torch.set_num_threads(3)
    freeze()
    coef,_=policy()
    cfg=Policy(**read(Path("examples/gqa/design.json"))["config"])
    if cfg.depth!=4 or CUT!=16:
        raise ValueError("Unexpected intervention layer")
    items=read(ROOT/"image/queries.json")
    old=prior()+read(gqa/"final/queries.json")
    if len(items)!=N_IMAGE or any(len({r[k] for r in old+items})!=1000+N_IMAGE for k in ("image","sha256")):
        raise ValueError("Image source overlap")
    runner=None
    for j,r in enumerate(items):
        src=ROOT/"image"/(r["image"]+".jpg")
        dest=OUT/"images"/f"{j}.json"
        if sha256(src.read_bytes()).hexdigest()!=r["sha256"]:
            raise ValueError("Bad image hash")
        if dest.exists():
            if read(dest)["sha"]!=r["sha256"]:
                raise ValueError("Stale result")
            continue
        if runner is None:
            runner=Runner()
        with Image.open(src) as im:
            image=im.convert("RGB")
        results=[]
        for q in r["items"]:
            outputs,idx,g=compare(runner,image,q["question"],cfg,coef)
            if j==0:
                for name in ("drop","legacy"):
                    ref=delayed(runner,image,q["question"],cfg,fuse=name=="legacy")
                    if ref["ids"]!=outputs[name] or ref["kept"]!=idx:
                        raise ValueError("Prefix replay does not match the original image pipeline")
                if runner.run(image,q["question"])["ids"]!=outputs["full"]:
                    raise ValueError("Full model mismatch")
            def hit(seq):
                return int(clean(runner.proc.tokenizer.decode(seq,skip_special_tokens=True))==clean(q["answer"]))
            results.append(dict(qid=int(q["qid"]),k=len(idx),gate=g,
                         kept=sha256(json.dumps(idx).encode()).hexdigest(),
                         correct={k:hit(v) for k,v in outputs.items()},
                         output={k:sha256(json.dumps(v).encode()).hexdigest() for k,v in outputs.items()}))
        dump(dest,dict(sha=r["sha256"],source=key(r["image"]),answers=results))
        print(j+1,"/",len(items),flush=True)


if __name__=="__main__":
    run()
