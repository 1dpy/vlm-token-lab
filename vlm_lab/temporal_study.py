"""Experiment 12. Predict before grading and resume only at source boundaries."""
import argparse
import json
from pathlib import Path
import time

import torch
import transformers

from .benchmark import save
from .evidence import apply_plan
from .media import VideoRunner,frames_for
from .order_probe import END
from .temporal import MODES,mix
from .temporal_data import PHASES,fingerprint,manifest,prior,sources
from .video_study import plan,prepare,verify_assets

SPEED=("full","dual","project")
FILES=("temporal.py","temporal_study.py","temporal_data.py","video_study.py","evidence.py",
       "media.py","order_probe.py","paired_media.py","video_files.json")


def design(phase,data):
    return dict(phase=phase,inputs=manifest(data),asset=verify_assets(),modes=list(MODES),
                files={f:fingerprint(Path(__file__).with_name(f)) for f in FILES},
                seed=20261228,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                transformers=transformers.__version__,cuda=torch.version.cuda)


def features(v,choice,mode,diagnostic=False):
    if mode=="full":
        return v,[]
    if mode=="drop":
        return v[choice.kept],[]
    if mode=="dual":
        return apply_plan(v,choice),[]
    return mix(v,choice,mode,diagnostic)


@torch.inference_mode()
def infer(runner,encoded,times,text,letters):
    v,pixels=encoded
    ids,span=runner.prompt(text+END,times)
    ref,ctrl=runner.prompt("Describe this video.",times)
    def probe(x):
        return runner.score(ids,span,x),runner.score(ref,ctrl,x)
    forward=probe(v)
    backward=probe(v.reshape(8,64,-1).flip(0).reshape_as(v))
    choice=plan("dual",v,forward,backward)
    row=dict(times=times,kept=choice.kept,links=choice.links,swaps=choice.swaps,modes={})
    for mode in MODES:
        x,scale=features(v,choice,mode,True)
        if mode=="scale":
            row["scales"]=scale
        if mode=="project" and scale!=row["scales"]:
            raise ValueError("Scale control mismatch")
        keep=list(range(512)) if mode=="full" else choice.kept
        pred,scores=runner.predict(runner.inputs(ids,x,keep),letters)
        row["modes"][mode]=dict(pred=pred,logits=scores)
    direct=dict(input_ids=ids[None],pixel_values=pixels,attention_mask=torch.ones_like(ids[None]))
    full=row["modes"]["full"]
    if runner.predict(direct,letters)!=(full["pred"],full["logits"]):
        raise RuntimeError("Pixel replay mismatch")
    row["verified"]=True
    return row


def reproduce(row,old):
    if (row["times"]!=old["times"] or row["kept"]!=old["modes"]["dual"]["kept"]
            or row["links"]!=old["modes"]["dual"]["links"] or
            row["swaps"]!=old["modes"]["dual"]["swaps"]):
        raise ValueError("Experiment 07 selection changed")
    for m in ("full","dual"):
        for key in ("logits","pred","correct"):
            if row["modes"][m][key]!=old["modes"][m][key]:
                raise ValueError(f"Experiment 07 mismatch in {m}.{key}")


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def measure(runner,frames,times,question,letters,mode):
    torch.cuda.reset_peak_memory_stats()
    t0=stamp()
    ids,v,_,forward,reverse=prepare(runner,frames,times,question,"full" if mode=="full" else "dual")
    choice=plan("full" if mode=="full" else "dual",v,forward,reverse)
    t1=stamp()
    x,_=features(v,choice,mode)
    t2=stamp()
    kept=choice.kept if choice else list(range(512))
    pred,logits=runner.predict(runner.inputs(ids,x,kept),letters)
    t3=stamp()
    return dict(mode=mode,ms=(t3-t0)*1000,prepare=(t1-t0)*1000,mix=(t2-t1)*1000,
                answer=(t3-t2)*1000,mib=torch.cuda.max_memory_allocated()/2**20,
                pred=pred,logits=logits,k=len(kept))


def timing(runner,data,out):
    results=[]
    for i,p in enumerate(data[:12]):
        item=p["items"][0]
        frames,times=frames_for(item["video"])
        args=runner,frames,times,item["question"],item["choices"]
        if i==0:
            for m in SPEED:
                measure(*args,m)
        for trial in range(3):
            offset=(i+trial)%3
            for m in SPEED[offset:]+SPEED[:offset]:
                r=measure(*args,m)
                r.update(source=p["source"],trial=trial)
                results.append(r)
        print("timing",i+1,"of 12",flush=True)
    save(out/"timing.json",results)


def run(phase,out):
    data=sources(phase)
    config=design(phase,data)
    old=prior(phase)
    out.mkdir(parents=True,exist_ok=True)
    path=out/"design.json"
    if path.exists():
        if json.loads(path.read_bytes())!=config:
            raise ValueError("Incompatible run directory")
    elif any(out.iterdir()):
        raise ValueError("Unversioned records")
    save(path,config)
    runner=VideoRunner()
    start=time.monotonic()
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
                images,times=frames_for(item["video"])
                with torch.inference_mode():
                    encoded=runner.encode(images)
                current=item["video"]
            row=infer(runner,encoded,times,item["question"],item["choices"])
            row["size"]=list(images[0].size)
            for m,x in row["modes"].items():
                x["correct"]=x["pred"]==item["label"]
            if old is not None:
                if old[i]["source"]!=p["source"]:
                    raise ValueError("Video order mismatch")
                reproduce(json.loads(json.dumps(row)),old[i]["rows"][j])
            rows.append(row)
        del encoded
        save(path,dict(source=p["source"],rows=rows))
        print(phase,i+1,"of",len(data),round(time.monotonic()-start,1),"s",flush=True)
    if phase=="fresh" and not (out/"timing.json").exists():
        timing(runner,data,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=PHASES)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    run(args.phase,args.out or Path("runs/temporal")/args.phase)
