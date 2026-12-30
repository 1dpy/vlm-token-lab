"""Locked paired trial. Test labels enter the records after all forward passes."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from .correctness import extract
from .r27_study import short_scores
from .r28_study import single,FILES
from .r28_dev import digest
from .r29_cache import parity,media
from .r29_fit import MODELS,score,weights
from .r29_data import ROOT,OUT,SIZES,check,load,key,stem,held,history,dump,train_rows,test_rows
from .temporal_data import fingerprint
from .local_probe import choose
from .retention import resume
from .media import VideoRunner
from .replay_runner import ReplayRunner

TIMED=("full","drop","reuse","retain","correct")
AREAS=("physics","abstraction","semantics","memory")
SCRIPTS=FILES+("correctness","r29_data","r29_cache","r29_fit","r29_study","r29_backbone",
               "r28_study","qwen_chat","r29_results")


def versions():
    return {k:fingerprint(Path(__file__).with_name(k+".py")) for k in SCRIPTS} | {
        "policy":fingerprint(Path("docs/29-protocol.md")),
        "qwen":fingerprint(Path(__file__).with_name("qwen_files.json"))}


def environment():
    import transformers
    from .video_study import verify_assets
    return dict(model=verify_assets(),torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(),transformers=transformers.__version__)


def descriptor(q):
    normalized=sorted(" ".join(x.lower().split()) for x in q["options"])
    return [key("stem/"+stem(q)),key(str([stem(q),normalized])),int(held(q)),AREAS.index(q["area"])]


def freeze():
    train=load(OUT/"training.json")
    weights()
    originals=train_rows()
    originals["test"]=test_rows()
    hashes,frames=history()
    ids=set()
    plan=dict(code=versions(),env=environment(),training=fingerprint(OUT/"training.json"),
              manifest={},inputs={})
    for split,rows in originals.items():
        path=ROOT/(split+".json")
        check(rows==load(path) and len(rows)==SIZES[split],"Split changed")
        plan["manifest"][split]=fingerprint(path)
        table=[]
        for i,r in enumerate(rows):
            _,_,h,s=media(r)
            uid=key(r["name"])
            check(h not in hashes and s not in frames and uid not in ids,"Duplicate source")
            hashes.add(h)
            frames.add(s)
            ids.add(uid)
            if split!="test":
                check(train[split][i]==[uid,h,s,len(r["questions"])],"Training provenance")
            table.append([uid,h,s,[descriptor(q) for q in r["questions"]]])
        plan["inputs"][split]=table
    p=OUT/"plan.json"
    if p.exists():
        check(load(p)==plan,"Refusing to replace the plan")
    else:
        dump(p,plan)
    print("Plan",fingerprint(p),flush=True)


def infer(engine,v,t,item,other,params,verify):
    question,opts=item
    f,meta=extract(engine,v,t,question,opts)
    ids,_,letters,x,cols,att,kept=meta
    old=choose(v,att.cpu().numpy()).kept
    scores={k:score(f,k,params).tolist() for k in MODELS}
    scores.update(retain=f["base"].tolist(),
                  full=engine.predict(engine.inputs(ids,v,list(range(512))),letters)[1],
                  drop=short_scores(engine,ids,v[old],old,letters),
                  reuse=resume(engine,x,cols,old,letters))
    if verify:
        parity(engine,v,meta,f,question)
    bad,_=extract(engine,other,t,question,opts,False)
    bad["base"]=f["base"]
    scores["mismatch"]=score(bad,"correct",params).tolist()
    turns=[]
    for k in (1,2):
        b,_=extract(engine,v,t,question,opts[k:]+opts[:k],False)
        turns.append(dict(retain=b["base"].tolist(),correct=score(b,"correct",params).tolist()))
    return dict(scores=scores,turns=turns,positions=digest(kept))


def timed(engine,rows,params,stamp):
    for i,r in enumerate(rows[:20]):
        dest=OUT/"times"/f"{i}.json"
        if dest.exists():
            check(load(dest)["plan"]==stamp,"Stale timings")
            continue
        frames,t,h,_=media(r)
        question,opts=(r["questions"][0][k] for k in ("question","options"))
        ref=load(OUT/"test"/f"{i}.json")["answers"][0]["scores"]
        times=[]
        for trial in range(-1,3):
            elapsed={}
            start=(i+max(trial,0))%len(TIMED)
            for method in TIMED[start:]+TIMED[:start]:
                torch.cuda.synchronize()
                tick=perf_counter()
                if method=="correct":
                    f,_=extract(engine,engine.encode(frames)[0],t,question,opts,False)
                    z=score(f,method,params)
                else:
                    z=single(engine,frames,t,question,opts,method,"region")
                torch.cuda.synchronize()
                elapsed[method]=round((perf_counter()-tick)*1000,3)
                check(np.allclose(z,ref[method],atol=1e-5,rtol=0),"Timing output changed")
            if trial>=0:
                times.append(elapsed)
        dump(dest,dict(sha=h,plan=stamp,trials=times))
        print("timed",i+1,flush=True)


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    p=OUT/"plan.json"
    plan,stamp=load(p),fingerprint(p)
    check(plan["code"]==versions() and plan["env"]==environment(),"Implementation or asset drift")
    check(fingerprint(OUT/"training.json")==plan["training"],"Fit drift")
    check(fingerprint(ROOT/"test.json")==plan["manifest"]["test"],"Sample drift")
    params=weights()
    rows=load(ROOT/"test.json")
    engine=ReplayRunner(VideoRunner())
    try:
        def encoded(i):
            r=rows[i]
            frames,t,h,s=media(r)
            check(plan["inputs"]["test"][i][:3]==[key(r["name"]),h,s],"Input changed")
            return engine.encode(frames)[0].clone(),t,h,s
        current=encoded(0)
        for i,r in enumerate(rows):
            v,t,h,s=current
            current=encoded((i+1)%len(rows))
            dest=OUT/"test"/f"{i}.json"
            if dest.exists():
                check(load(dest)["plan"]==stamp and load(dest)["sha"]==h,"Stale prediction")
                continue
            results=[infer(engine,v,t,(q["question"],q["options"]),current[0],params,j==0)
                     for j,q in enumerate(r["questions"])]
            for a,q in zip(results,r["questions"],strict=True):
                a.update(label=q["answer_id"],qid=q["id"])
            dump(dest,dict(sha=h,frames=s,plan=stamp,source=key(r["name"]),
                           wrong_source=current[2],answers=results))
            if i%8==7 or not i:
                print("test",i+1,flush=True)
        timed(engine,rows,params,stamp)
    finally:
        engine.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    freeze() if p.parse_args().freeze else run()
