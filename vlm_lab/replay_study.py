"""Experiment 13. Same-input comparison against eager inference and archive 12."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .benchmark import save
from .media import VideoRunner,frames_for
from .order_probe import END
from .replay_runner import ReplayRunner
from .temporal import mix
from .temporal_data import PHASES,ROOT,fingerprint,sources
from .temporal_results import audit,load
from .temporal_study import design,measure
from .video_study import plan

SPEED=("orig_full","fast_full","orig_project","vision_project","fast_project")
FILES=("replay_kernels.py","replay_runner.py","replay_study.py","temporal_results.py")


def infer(runner,v,times,text,letters):
    ids,span=runner.prompt(text+END,times)
    ref,ctrl=runner.prompt("Describe this video.",times)
    def probe(x):
        return runner.score(ids,span,x),runner.score(ref,ctrl,x)
    fwd=probe(v)
    rev=probe(v.reshape(8,64,-1).flip(0).reshape_as(v))
    choice=plan("dual",v,fwd,rev)
    x,scales=mix(v,choice,"project",True)
    result=dict(times=times,kept=choice.kept,links=choice.links,swaps=choice.swaps,scales=scales)
    for m,visual,keep in (("full",v,list(range(512))),("project",x,choice.kept)):
        args=runner.inputs(ids,visual,keep)
        pred,logits=runner.predict(args,letters)
        result[m]=dict(pred=pred,logits=logits)
    return json.loads(json.dumps(result)),fwd+rev,x,[len(ids),len(ref),len(args["input_ids"][0])]


def compare(base,fast,images,times,item,old):
    (v,pixels),(vg,pg)=images
    args=times,item["question"],item["choices"]
    a,att,x,lengths=infer(base,v,*args)
    fast.fallbacks.clear()
    b,bt,y,sizes=infer(fast,vg,*args)
    checks=dict(pixels=torch.equal(pixels,pg),visual=torch.equal(v,vg),mixed=torch.equal(x,y),
                lengths=lengths==sizes,budget=len(a["kept"])==len(b["kept"])==len(old["kept"]))
    for i,(u,w) in enumerate(zip(att,bt,strict=True)):
        checks[f"map{i}"]=np.array_equal(u,w)
    for k in ("times","kept","links","swaps","scales"):
        checks[k]=a[k]==b[k]==old[k]
    for m in ("full","project"):
        for k in ("logits","pred"):
            checks[m+"_"+k]=a[m][k]==b[m][k]==old["modes"][m][k]
    if not all(checks.values()):
        print("difference",item["video"],lengths,[k for k,v in checks.items() if not v],flush=True)
    return dict(checks=checks,lengths=lengths,fallback=list(fast.fallbacks),
                k=len(b["kept"]),full=b["full"],project=b["project"])


def allocated():
    return torch.cuda.memory_allocated()/2**20


def timing(base,fast,data,out):
    results=[]
    for i,p in enumerate(data[:12]):
        item=p["items"][0]
        frames,times=frames_for(item["video"])
        def timed(m):
            fast.vision_only=m=="vision_project"
            runner=base if m.startswith("orig") else fast
            fast.fallbacks.clear()
            before=allocated()
            build=fast.build_ms
            r=measure(runner,frames,times,item["question"],item["choices"],m.split("_")[-1])
            r.update(method=m,source=p["source"],resident=before,graphs=len(fast.graphs),
                     build=fast.build_ms-build,fallback=list(fast.fallbacks))
            return r
        for m in SPEED:
            timed(m)
        for trial in range(5):
            offset=(i+trial)%5
            for m in SPEED[offset:]+SPEED[:offset]:
                r=timed(m)
                if r["build"]:
                    raise RuntimeError("Unexpected capture in timed trial")
                r["trial"]=trial
                results.append(r)
        print("timing",i+1,"of 12",flush=True)
    save(out/"timing.json",results)


@torch.inference_mode()
def run(phase,out):
    data=sources(phase)
    meta,records,oldtime=load(ROOT/phase)
    audit(meta,records,oldtime,True)
    config=design(phase,data)
    if config!=meta:
        raise ValueError("Experiment 12 environment or asset mismatch")
    config.update(speed=list(SPEED),replay_seed=20261231,
                  replay={f:fingerprint(Path(__file__).with_name(f)) for f in FILES})
    out.mkdir(parents=True,exist_ok=True)
    path=out/"design.json"
    if path.exists():
        if json.loads(path.read_bytes())!=config:
            raise ValueError("Incompatible run directory")
    elif any(out.iterdir()):
        raise ValueError("Unversioned records")
    save(path,config)
    base=VideoRunner()
    fast=ReplayRunner(base)
    start=time.monotonic()
    before=allocated()
    try:
        for i,p in enumerate(data):
            path=out/f"source-{i:03}.json"
            if path.exists():
                if json.loads(path.read_bytes())["source"]!=p["source"]:
                    raise ValueError("Invalid resume index")
                continue
            rows=[]
            current=None
            for j,item in enumerate(p["items"]):
                if current!=item["video"]:
                    frames,times=frames_for(item["video"])
                    images=base.encode(frames),fast.encode(frames)
                    current=item["video"]
                rows.append(compare(base,fast,images,times,item,records[i]["rows"][j]))
            del images
            save(path,dict(source=p["source"],rows=rows,build=fast.build_ms,graphs=len(fast.graphs),
                           base=before,resident=allocated()))
            print(phase,i+1,"of",len(data),round(time.monotonic()-start,1),"s",flush=True)
        if phase=="fresh" and not (out/"timing.json").exists():
            timing(base,fast,data,out)
    finally:
        fast.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=PHASES)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    run(args.phase,args.out or Path("runs/replay")/args.phase)
