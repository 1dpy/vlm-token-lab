"""Single pass on each partition, after locking the program and inputs."""
from pathlib import Path
import argparse
from time import perf_counter
import numpy as np
from PIL import Image
import torch

from .r30_data import ROOT,OUT,load,dump,check,GROUPS,CLOCK
from .r30_audit import MANIFEST,records,frames,describe
from .r29_study import environment,versions as old_versions
from .r29_fit import score,weights
from .r29_cache import parity
from .r28_study import single
from .r28_dev import digest
from .r27_study import short_scores
from .correctness import extract
from .local_probe import choose
from .media import VideoRunner
from .replay_runner import ReplayRunner
from .temporal_data import fingerprint

BASE=("full","drop","retain","correct","kept")
EXTRA="subtract"
WEIGHT="a8d84571cfcfce9562a10d3bbfb5548b94cccb20c1a53410f1eb3f4f8e28346a"


def versions():
    return old_versions()|{p:fingerprint(Path(__file__).with_name(p+".py")) for p in
        ("r30_data","r30_audit","r30_study","r30_results","r28_audit")}|{
        "protocol30":fingerprint(Path("docs/30-protocol.md"))}


def methods(candidate):
    return BASE+((EXTRA,) if candidate else ())


def plan(phase):
    p=OUT/(phase+"_inputs.json")
    data=load(p)
    check(load(OUT.parent/"r29/training.json")["digest"]==WEIGHT,"R29 head drift")
    weights()
    stamp=dict(code=versions(),manifest=MANIFEST,params=WEIGHT,env=environment(),
               inputs=fingerprint(p),extra=True)
    if phase=="confirm":
        from .r30_results import development
        prev=load(OUT/"dev_plan.json")
        check(stamp["code"]==prev["code"] and stamp["env"]==prev["env"],"Changes after development")
        result=development(load(OUT/"dev_inputs.json"),prev,
                           [load(OUT/"dev"/f"{i}.json") for i in range(36)])
        check(result==load(OUT/"decision.json"),"Changed gate")
        stamp.update(extra=result["advance"],decision=fingerprint(OUT/"decision.json"))
    dest=OUT/(phase+"_plan.json")
    if dest.exists():
        check(load(dest)==stamp,"Protocol drift")
    else:
        dump(dest,stamp)
    print(phase,"locked",fingerprint(dest),"extra",stamp["extra"],flush=True)
    return data,stamp,fingerprint(dest)


def adjust(fields,params):
    return score(fields,"correct",params)-(score(fields,"text",params)-fields["base"])


def one(engine,v,stem,opts,params,extra,verify=False):
    f,meta=extract(engine,v,CLOCK,stem,opts,extra)
    ids,_,letters,_,_,att,kept=meta
    old=choose(v,att.cpu().numpy()).kept
    check(len(set(old))==len(set(kept))==176,"Budget")
    logits=dict(full=engine.predict(engine.inputs(ids,v,list(range(512))),letters)[1],
                drop=short_scores(engine,ids,v[old],old,letters),retain=f["base"].tolist(),
                correct=score(f,"correct",params).tolist(),kept=score(f,"kept",params).tolist())
    if extra:
        logits[EXTRA]=adjust(f,params).tolist()
    if verify:
        parity(engine,v,meta,f,stem)
    return dict(scores=logits,positions=digest(kept),old=digest(old))


def predict(engine,images,stem,opts,params,extra,turns):
    # Call boundary excludes side identity, other frames, source name, task and annotations.
    v=engine.encode(images)[0]
    return [one(engine,v,stem,opts[i:]+opts[:i],params,extra,i==0) for i in range(turns)]


def as_images(x):
    return [Image.fromarray(a) for a in x]


def timing(engine,items,rows,params,extra,stamp):
    keys=methods(extra)
    for i in timing_ids(items):
        path=OUT/"times"/f"{i}.json"
        if path.exists():
            check(load(path)["plan"]==stamp,"Stale time")
            continue
        r=rows[i]
        ref=load(OUT/"confirm"/f"{i}.json")
        arrays,src=frames(r)
        check(describe(r,arrays,src)==items[i],"Timed source mismatch")
        stem,opts=r["question"],r["options"]
        trials=[]
        for side,x in enumerate(arrays):
            images=as_images(x)
            trial=[]
            for repeat in range(-1,3):
                first=(i+side+max(repeat,0))%len(keys)
                elapsed={}
                for m in keys[first:]+keys[:first]:
                    torch.cuda.synchronize()
                    start=perf_counter()
                    if m in ("full","drop","retain"):
                        z=single(engine,images,CLOCK,stem,opts,m,"region")
                    else:
                        f,_=extract(engine,engine.encode(images)[0],CLOCK,stem,opts,m==EXTRA)
                        z=adjust(f,params) if m==EXTRA else score(f,m,params)
                    torch.cuda.synchronize()
                    elapsed[m]=round((perf_counter()-start)*1000,3)
                    check(np.allclose(z,ref["sides"][side][0]["scores"][m],rtol=0,atol=1e-5),"Timing mismatch")
                if repeat>=0:
                    trial.append(elapsed)
            trials.append(trial)
        dump(path,dict(index=i,plan=stamp,trials=trials))
        print("timed",i,flush=True)


def timing_ids(items):
    return sorted(i for g in range(3) for i in [j for j,r in enumerate(items) if r["group"]==g][:6])


@torch.inference_mode()
def run(phase):
    torch.set_num_threads(3)
    rows=records()[phase]
    data,meta,stamp=plan(phase)
    extra=meta["extra"]
    params=weights()
    engine=ReplayRunner(VideoRunner())
    try:
        gray=[Image.new("RGB",(448,252),(128,128,128)) for _ in range(8)]
        for i,(r,entry) in enumerate(zip(rows,data["rows"],strict=True)):
            path=OUT/phase/f"{i}.json"
            if path.exists():
                check(load(path)["plan"]==stamp,"Stale pair")
                continue
            arrays,src=frames(r)
            check(describe(r,arrays,src)==entry,"Frame or annotation mismatch")
            args=(r["question"],r["options"],params,extra)
            sides=[predict(engine,as_images(x),*args,3) for x in arrays]
            neutral=predict(engine,gray,*args,1)[0]
            dump(path,dict(index=i,plan=stamp,prompt=entry["prompt"],sides=sides,gray=neutral))
            if not i or (i+1)%12==0:
                print(phase,i+1,"/",len(rows),flush=True)
        if phase=="confirm":
            timing(engine,data["rows"],rows,params,extra,stamp)
    finally:
        engine.close()
    if phase=="dev":
        from .r30_results import development
        result=development(data,meta,[load(OUT/phase/f"{i}.json") for i in range(len(rows))])
        dump(OUT/"decision.json",result)
        print("gate",result["advance"],result["net"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["dev","confirm"])
    run(parser.parse_args().phase)
