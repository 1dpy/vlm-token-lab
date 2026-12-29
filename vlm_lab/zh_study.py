"""Batched free generation on local videos, with no references or answer options."""
import json
import time
from .zh_cache import OUT, fetch
from .zh_cases import tasks
from .attribute_study import previous

LIMIT=48
SHORT="请用一句短话回答。"


def generate(run,args):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from transformers import DynamicCache
    def pad(items):
        return pad_sequence(items,batch_first=True,padding_side="left")
    ids=pad([t[0][0] for t in args])
    mask=pad([torch.ones_like(t[0][0]) for t in args])
    ids[mask==0]=args[0][0][0,0]
    pos=pad([t[2][:,0].T for t in args]).permute(2,0,1)
    embed=pad([t[1][0] for t in args])
    cache=DynamicCache(config=run.lm.config)
    kwargs=dict(inputs_embeds=embed,position_ids=pos)
    done={}
    made=[[] for a in args]
    for step in range(LIMIT):
        state=run.lm(**kwargs,attention_mask=mask,use_cache=True,past_key_values=cache)
        logits=run.net.lm_head(state.last_hidden_state[:,-1]).float()
        tok=run.penalty(ids,logits).argmax(1,keepdim=True)
        for i,k in enumerate(tok[:,0].tolist()):
            if i in done:
                continue
            if k in run.ends:
                done[i]=True
            else:
                made[i].append(k)
        if len(done)==len(args):
            break
        ids=torch.cat([ids,tok],dim=1)
        mask=torch.cat([mask,torch.ones_like(tok)],dim=1)
        kwargs=dict(input_ids=tok,position_ids=pos[:,:,-1:]+step+1)
    return [dict(text=run.proc.tokenizer.decode(t,skip_special_tokens=True,
            clean_up_tokenization_spaces=False).strip(),tokens=len(t),limited=i not in done)
            for i,t in enumerate(made)]


def packed(run,args):
    """Bound peak prefill memory without sorting examples by the answer."""
    import torch
    try:
        return generate(run,args)
    except torch.OutOfMemoryError:
        if len(args)==1:
            raise
    torch.cuda.empty_cache()
    h=len(args)//2
    return packed(run,args[:h])+packed(run,args[h:])


def one_batch(run,group,variant):
    batch=[]
    metadata=[]
    second=[]
    for r in group:
        frames,times,indices,sha=fetch(r)
        question=r["q"]+SHORT
        from .story import policy
        method=policy(question) if variant=="combined" else variant
        if method in ("base","control"):
            kind,views,ts,notes="video",frames,times,""
        else:
            from .story import prepare_views
            kind,views,ts,notes=prepare_views(frames,times,question,method)
        visual=run.encode(kind,views)
        args,_=run.prepare(visual,kind,ts,question,[],notes)
        batch.append(args)
        if r["follow"] and variant=="base":
            second.append((len(batch)-1,visual,times,question))
        metadata.append(dict(**r,indices=indices,sha=sha,visual=len(visual.values),input=kind))
    answers=packed(run,batch)
    for meta,a in zip(metadata,answers,strict=True):
        meta["first"]=a
    if second:
        variants=[]
        for idx,visual,times,question in second:
            prior=[[question,answers[idx]["text"]]]
            args,_=run.prepare(visual,"video",times,group[idx]["follow"]+SHORT,prior,"")
            variants.append(args)
        replies=packed(run,variants)
        for v,a in zip(second,replies,strict=True):
            metadata[v[0]]["second"]=a
    return metadata


def study(variant,split="all",size=6,run=None):
    import torch
    torch.set_num_threads(4)
    check=variant in ("control","combined")
    rows=sorted(tasks(check),key=lambda r:(r["split"],not bool(r["follow"])))
    if variant not in ("base","control","combined"):
        from .story import route
        rows=[r for r in rows if route(r["q"]+SHORT,variant)]
    if split!="all":
        rows=[r for r in rows if r["split"]==split]
    path=OUT/(variant+".jsonl")
    seen={v["key"]:v for v in previous(path)}
    todo=[r for r in rows if r["key"] not in seen]
    if not todo:
        return
    from .qwen_chat import QwenChat
    if run is None:
        run=QwenChat()
    with torch.inference_mode(),path.open("a",encoding="utf8") as f:
        for i in range(0,len(todo),size):
            start=time.perf_counter()
            result=one_batch(run,todo[i:i+size],variant)
            for v in result:
                print(json.dumps(v,ensure_ascii=False),file=f,flush=True)
            print(variant,i+len(result),len(todo),"batch_s",round(time.perf_counter()-start,1),
                  "peak",int(torch.cuda.max_memory_allocated()/2**20),flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("variant",choices=("base","strip","motion","check"))
    parser.add_argument("--split",choices=("all","test","dev"),default="all")
    parser.add_argument("--size",type=int,default=6)
    args=parser.parse_args()
    if args.variant=="check":
        from .qwen_chat import QwenChat
        runner=QwenChat()
        for name in ("control","combined"):
            study(name,size=args.size,run=runner)
    else:
        study(args.variant,args.split,args.size)
