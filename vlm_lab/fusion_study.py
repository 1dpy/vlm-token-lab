"""Pre-registered image comparison for experiment 11. One device, pair-wise resume."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers

from .benchmark import clean,read,save
from .detail_head import probability,visible_area
from .detail_results import load
from .detail_study import SOURCE,fingerprint
from .fit_detail import image_for,manifest
from .fusion import MODES,FusionGuide,FusionRunner
from .fusion_data import FOLDER,N
from .gqa import ROOT
from .image_transfer import REFERENCE
from .policy import Policy,select

HEAD=Path("examples/detail/head.json")


def setup(phase):
    prior=read(ROOT/"pairs.json")
    fit=read(HEAD)
    old=manifest(prior)+fit["fit"]+read(Path("examples/detail/hold/design.json"))["inputs"]
    if phase=="dev":
        data=[p for p in prior if p["split"]=="dev"]
        folder=ROOT
        ref=load(Path("examples/detail/dev"))
    elif phase=="hold":
        data=read(FOLDER/"pairs.json")
        if len(data)!=N or any(p["split"]!="fusion" for p in data):
            raise ValueError("Unexpected fresh sample")
        for key in ("image","sha256"):
            a,b={p[key] for p in old},{p[key] for p in data}
            if len(a)!=344 or len(b)!=N or a&b:
                raise ValueError("Data leakage")
        folder,ref=FOLDER,None
    else:
        raise ValueError(phase)
    files=SOURCE+("fusion.py","fusion_data.py","fusion_study.py","fusion_metrics.py")
    design=dict(phase=phase,inputs=manifest(data),head=fingerprint(HEAD),
                files={f:fingerprint(Path(__file__).with_name(f)) for f in files},
                modes=list(MODES),model="LLaVA-1.5-7B NF4",config=fit["config"],limit=6,
                torch=str(torch.__version__),transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(),seed=20261227)
    return data,folder,ref,design,fit


def first_step(runner,image,question,mode,cfg,k,guide):
    first=[]
    def watch(_module,_args,result):
        if not first:
            first.append(result[0,-1].detach().clone())
    handle=runner.net.lm_head.register_forward_hook(watch)
    try:
        if mode=="full":
            out=runner.run(image,question,limit=6)
        else:
            out=runner.run(image,question,"adaptive",cfg,guide=guide,matched_count=k,limit=6)
            if out["budget_check"]["cpu"]["count"]!=k or out["count"]!=k:
                raise RuntimeError("Inconsistent budget")
    finally:
        handle.remove()
    scores=first[0].float().cpu().numpy()
    if int(scores.argmax())!=out["ids"][0] or not np.isfinite(scores).all():
        raise RuntimeError("First-token score mismatch")
    return out,scores


def infer(runner,image,text,neutral,cfg,weights):
    from .fusion_metrics import measure
    score,maps=runner.extract(image,text,cfg)
    k=len(select(score,cfg))
    field=probability(maps,runner.area,weights)
    row=dict(k=k,modes={})
    raw=[]
    for m in MODES:
        guide=FusionGuide(neutral,runner,m,loc=field) if m!="full" else None
        out,logits=first_step(runner,image,text,m,cfg,k,guide)
        raw.append(logits)
        if m!="full":
            for key,value in (("kept",out["kept"]),("reserved",guide.reserved),("swaps",out["swaps"])):
                if row.setdefault(key,value)!=value:
                    raise ValueError("Mask changed across methods")
            if m=="strict":
                row["strict"]=out["links"]
            elif m!="drop":
                if row.setdefault("expanded",out["links"])!=out["links"]:
                    raise RuntimeError("Assignment changed")
                if row.setdefault("cosine",guide.cosines)!=guide.cosines:
                    raise RuntimeError("Cosine changed")
        row["modes"][m]=dict(ids=out["ids"],prediction=out["prediction"],
                              **measure(raw[0],logits))
    available=visible_area(image.size)>0
    available[row["kept"]]=False
    row["available"]=int(available.sum())
    return row,np.stack(raw)


def replay_dev(previous,row):
    if (previous["qid"]!=row["qid"] or previous["k"]!=row["k"] or
            previous["modes"]["guard"]["kept"]!=row["kept"] or
            previous["modes"]["guard"]["links"]!=row["strict"]):
        raise ValueError("Experiment 10 geometry does not reproduce")
    for a,b in (("full","full"),("guard","strict"),("drop","drop")):
        if previous["modes"][a]["ids"]!=row["modes"][b]["ids"]:
            raise ValueError("Experiment 10 output does not reproduce")


def run(phase,out):
    data,folder,ref,design,head=setup(phase)
    cfg=Policy(**head["config"])
    out.mkdir(parents=True,exist_ok=True)
    raw_dir=out/"logits"
    raw_dir.mkdir(exist_ok=True)
    meta,records=out/"design.json",out/"records.json"
    if (meta.exists() and read(meta)!=design) or (records.exists() and not meta.exists()):
        raise ValueError("Run directory is incompatible")
    save(meta,design)
    pairs=read(records) if records.exists() else []
    if [p["image"] for p in pairs]!=[p["image"] for p in data[:len(pairs)]]:
        raise ValueError("Unexpected resume position")
    if len(pairs)==len(data):
        return
    runner=FusionRunner()
    for i in range(len(pairs),len(data)):
        pair=data[i]
        image=image_for(pair,folder)
        neutral=runner.run(image,REFERENCE,"adaptive",replace(cfg,prior=0.),score_only=True).numpy()
        rows,arrays=[],[]
        for j,item in enumerate(pair["items"]):
            row,logits=infer(runner,image,item["question"],neutral,cfg,head["weights"])
            row["qid"]=item["qid"]
            for v in row["modes"].values():
                v["correct"]=clean(v["prediction"])==clean(item["answer"])
            if ref is not None:
                replay_dev(ref[i]["rows"][j],json.loads(json.dumps(row)))
            rows.append(row)
            arrays.append(logits)
        packed=np.stack(arrays).astype("<f4")
        np.save(raw_dir/(pair["image"]+".npy"),packed,allow_pickle=False)
        pairs.append(dict(image=pair["image"],size=list(image.size),rows=rows,
                          digest=hashlib.sha256(packed.tobytes()).hexdigest()))
        save(records,pairs)
        print(phase,len(pairs),"of",len(data),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("dev","hold"))
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    run(a.phase,a.out or Path("runs/fusion")/a.phase)
