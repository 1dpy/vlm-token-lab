"""Run one locked, paired pass per source. No answer is accepted by a selector."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .change_frames import read
from .local_probe import choose
from .media import VideoRunner
from .r27_cache import prompt
from .r27_study import short_scores
from .r27_results import load,lines,check
from .r28_choice import development
from .r28_data import ROOT,OUT,dump,history,select_rows,key,previous,N
from .r28_dev import digest,validate
from .r28_transfer import select_rows as objects,M
from .replay_runner import ReplayRunner
from .retention import probe,resume,positions,motion,UNIFORM
from .temporal import mix
from .temporal_data import fingerprint

TIMED=("full","drop","legacy","reuse","retain")
FILES=("retention","r28_dev","r28_choice","r28_data","r28_transfer","r28_study","r27_study",
       "r27_cache","r27_results","media","change_data","change_frames","local_probe","evidence",
       "replay_runner","replay_kernels","temporal","order_probe")
GROUPS=(("video","questions.json",N,710),("objects","objects.json",M,176))


def versions():
    return {k:fingerprint(Path(__file__).with_name(k+".py")) for k in FILES} | {
            n:fingerprint(Path("docs")/("28-"+n+".md")) for n in ("development","protocol")}


def media(group,r):
    p=ROOT/group/r["name"]
    frames,t,h,s=read(p.with_suffix(".npz"))
    check(len(frames)==len(t)==8 and np.all(np.diff(t)>0),"Bad frame clock")
    check(h==sha256(p.with_suffix(".mp4").read_bytes()).hexdigest(),"Changed source")
    return frames,t,h,s


def freeze():
    import transformers
    from .video_study import verify_assets
    from .change_data import metadata
    choice=development([load(OUT/"dev"/f"{i}.json") for i in range(128)])
    check(load(OUT/"choice.json")==choice,"Candidate changed")
    hashes,frames=history()
    frames.update(r["frames"] for r in lines(Path("examples/changes/scores.jsonl")))
    plan=dict(code=versions(),selected=choice["selected"],model=verify_assets(),
              torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),transformers=transformers.__version__)
    last=set(load(Path("examples/adaptive/plan.json"))["sources"])
    seen={q["question"].lower().strip() for name,row in metadata().items()
          if previous(name) in last for q in row[:4]}
    check(len(seen)==97,"R27 question audit")
    for group,name,n,total in GROUPS:
        rows=load(ROOT/name)
        check(rows==(select_rows() if group=="video" else objects()),"Changed split")
        check(len(rows)==n and sum(len(r["questions"]) for r in rows)==total,"Changed sample")
        inputs=[]
        for r in rows:
            _,_,h,s=media(group,r)
            check(h not in hashes and s not in frames,"Prior or duplicated input")
            hashes.add(h)
            frames.add(s)
            inputs.append([key(r["name"]),h,s])
        stems=[q["question"].lower().strip() for r in rows for q in r["questions"]]
        plan[group]=dict(inputs=inputs,manifest=fingerprint(ROOT/name),distinct=len(set(stems)),
                         repeated=sum(x in seen for x in stems))
        print(group,n,total,"stems",plan[group]["distinct"],"seen",plan[group]["repeated"],flush=True)
    path=OUT/"plan.json"
    if path.exists():
        check(plan==load(path),"Refusing to change a frozen plan")
    else:
        dump(path,plan)
    print("Locked:",plan["selected"],flush=True)


def read_plan():
    import transformers
    from .video_study import verify_assets
    p=load(OUT/"plan.json")
    check(p["code"]==versions() and p["model"]==verify_assets(),"Algorithm or assets changed")
    check(p["gpu"]==torch.cuda.get_device_name() and p["torch"]==str(torch.__version__)
          and p["transformers"]==transformers.__version__,"Changed environment")
    for group,name,_,_ in GROUPS:
        check(p[group]["manifest"]==fingerprint(ROOT/name),"Changed manifest")
    return p


def prepare(engine,v,t,stem,options,selected):
    text,letters=prompt(stem,options)
    ids,span=engine.prompt(text,t)
    x,cols,att,score=probe(engine,ids,span,v,stem)
    new=positions(score,selected,motion(v) if selected=="pair" else None)
    return ids,letters,x,cols,att,new


def score_clip(engine,v,t,questions,selected,parity):
    cached=[prepare(engine,v,t,q["question"],q["options"],selected) for q in questions]
    records=[]
    for j,(ids,letters,x,cols,att,new) in enumerate(cached):
        old=choose(v,att)
        s=old.kept
        check(len(set(s))==len(set(new))==176,"Selection budget")
        scores=dict(full=engine.predict(engine.inputs(ids,v,list(range(512))),letters)[1],
                    drop=short_scores(engine,ids,v[s],s,letters),
                    legacy=short_scores(engine,ids,mix(v,old,"project")[0],s,letters),
                    early=short_scores(engine,ids,v[new],new,letters),
                    compact=resume(engine,x,cols,s,letters,compact=True),
                    reuse=resume(engine,x,cols,s,letters),
                    uniform=resume(engine,x,cols,UNIFORM,letters),
                    retain=resume(engine,x,cols,new,letters))
        if parity and j==0:
            validate(engine,ids,v,x,cols,letters,new,scores["retain"],scores["full"])
        row=dict(scores=scores,old=s,new=new)
        if len(cached)>1:
            other=cached[(j+1)%len(cached)][-1]
            scores["swap"]=resume(engine,x,cols,other,letters)
            row["swapped"]=digest(other)
        records.append(row)
    return records


def single(engine,frames,t,stem,options,method,selected):
    text,letters=prompt(stem,options)
    ids,span=engine.prompt(text,t)
    v=engine.encode(frames)[0]
    if method=="full":
        return engine.predict(engine.inputs(ids,v,list(range(512))),letters)[1]
    if method in ("drop","legacy"):
        old=choose(v,engine.score(ids,span,v))
        x=v[old.kept] if method=="drop" else mix(v,old,"project")[0]
        return short_scores(engine,ids,x,old.kept,letters)
    x,cols,att,score=probe(engine,ids,span,v,stem)
    if method=="reuse":
        kept=choose(v,att).kept
    elif method=="retain":
        kept=positions(score,selected,motion(v) if selected=="pair" else None)
    else:
        raise ValueError(method)
    return resume(engine,x,cols,kept,letters)


def timed(engine,rows,selected):
    for i,row in enumerate(rows[:20]):
        path=OUT/"times"/f"{i}.json"
        if path.is_file():
            continue
        frames,t,h,_=media("video",row)
        q=row["questions"][0]
        ref=load(OUT/"video"/f"{i}.json")
        check(ref["sha"]==h,"Timing source")
        trials=[]
        for r in range(-1,3):
            start=(i+max(0,r))%len(TIMED)
            elapsed={}
            for method in TIMED[start:]+TIMED[:start]:
                torch.cuda.synchronize()
                t0=perf_counter()
                result=single(engine,frames,t,q["question"],q["options"],method,selected)
                torch.cuda.synchronize()
                ms=(perf_counter()-t0)*1000
                check(np.allclose(ref["answers"][0]["scores"][method],result,rtol=0,atol=1e-5),
                      "Timed path changed logits")
                elapsed[method]=round(ms,3)
            if r>=0:
                trials.append(elapsed)
        dump(path,dict(sha=h,trials=trials))
        print("timed",i+1,flush=True)


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    plan=read_plan()
    stamp=fingerprint(OUT/"plan.json")
    engine=ReplayRunner(VideoRunner())
    try:
        for group,name,n,_ in GROUPS:
            for i,row in enumerate(load(ROOT/name)):
                dest=OUT/group/f"{i}.json"
                frames,t,h,s=media(group,row)
                uid=key(row["name"])
                check(plan[group]["inputs"][i]==[uid,h,s],"Source changed")
                if dest.exists():
                    prev=load(dest)
                    check(prev["plan"]==stamp and prev["sha"]==h,"Stale answer")
                    continue
                v=engine.encode(frames)[0]
                items=[{k:q[k] for k in ("question","options")} for q in row["questions"]]
                answers=score_clip(engine,v,t,items,plan["selected"],i%48==0)
                for a,q in zip(answers,row["questions"],strict=True):
                    a.update(label=q["answer_id"],qid=q["id"])
                dump(dest,dict(plan=stamp,sha=h,frames=s,source=uid,answers=answers))
                if i%8==7 or not i:
                    print(group,i+1,"/",n,flush=True)
        timed(engine,load(ROOT/"questions.json"),plan["selected"])
    finally:
        engine.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    if p.parse_args().freeze:
        freeze()
    else:
        run()
