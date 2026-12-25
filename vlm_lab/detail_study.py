"""Frozen six-way matched image study, with atomic resume at pair boundaries."""
import argparse
from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np
import torch
import transformers

from .benchmark import clean,read,save
from .detail import MODES, DetailGuide
from .detail_data import FOLDER
from .detail_head import DetailRunner, probability, visible_area
from .diagnostics import overlap
from .fit_detail import check_split, image_for, manifest
from .gqa import ROOT
from .image_transfer import REFERENCE
from .policy import Policy,select

STUDY=Path("examples/detail")
SOURCE=("detail_head.py","detail.py","fit_detail.py","detail_data.py","detail_study.py",
        "llava.py","evidence.py","policy.py","diagnostics.py","benchmark.py","image_transfer.py")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def setup(phase,head_path):
    if phase not in ("dev","hold"):
        raise ValueError("Unknown phase")
    prior=read(ROOT/"pairs.json")
    fit,hold=read(FOLDER/"fit.json"),read(FOLDER/"hold.json")
    check_split(prior,fit,hold)
    head=read(head_path)
    old=read(Path("examples/gqa/design.json"))
    if head["fit"]!=manifest(fit) or old["config"]!=head["config"]:
        raise ValueError("Head metadata differs")
    dev=[p for p in prior if p["split"]=="dev"]
    pairs=dev if phase=="dev" else hold
    folder=ROOT if phase=="dev" else FOLDER
    budgets=old["dev_counts"] if phase=="dev" else [None]*(2*len(hold))
    design=dict(phase=phase, model="LLaVA-1.5-7B NF4", config=head["config"],
                weights=fingerprint(head_path), inputs=manifest(pairs), modes=list(MODES),
                methods={n:fingerprint(Path(__file__).with_name(n)) for n in SOURCE},
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                transformers=transformers.__version__,limit=6,small_threshold=.02)
    return pairs,folder,budgets,head,design


def infer(runner,image,questions,weights,cfg,budgets):
    """No answers, boxes, image IDs or question IDs are passed to this function."""
    area=visible_area(image.size)
    ref=runner.run(image,REFERENCE,"adaptive",replace(cfg,prior=0.),score_only=True).numpy()
    maps,counts=[],[]
    for question in questions:
        scores,features=runner.extract(image,question,cfg)
        counts.append(len(select(scores,cfg)))
        maps.append(probability(features,area,weights))
    outputs=[]
    for j,text in enumerate(questions):
        k=budgets[j] or counts[j]
        if k!=counts[j]:
            raise RuntimeError("CPU calibration count changed")
        modes={}
        for mode in MODES:
            if mode=="full":
                answer=runner.run(image,text,"full",limit=6)
            else:
                loc=maps[1-j] if mode=="other" else maps[j]
                guide=DetailGuide(ref,area,mode,loc)
                answer=runner.run(image,text,"adaptive",cfg,guide=guide,matched_count=k,limit=6)
                if answer["budget_check"]["cpu"]["count"]!=k or answer["count"]!=k:
                    raise RuntimeError("Inconsistent budget")
            modes[mode]=dict(prediction=answer["prediction"],ids=answer["ids"],
                             kept=answer["kept"] if mode!="full" else [],
                             links=answer.get("links",[]),swaps=answer.get("swaps",[]),
                             reserved=guide.reserved if mode!="full" else [])
        if modes["guard"]["kept"]!=modes["drop"]["kept"]:
            raise RuntimeError("Fusion comparison requires the same mask")
        outputs.append(dict(k=k,modes=modes))
    return outputs


def grade(outputs,pair,size):
    """Only after both answers have been computed, attach box and answer diagnostics."""
    area=visible_area(size)
    for r,q in zip(outputs,pair["items"],strict=True):
        weights=overlap(q["box"],*size)
        if not np.isfinite(weights).all() or weights.sum()<=0:
            raise ValueError("Box has no valid area")
        r["qid"]=q["qid"]
        r["small"]=q["box"][2]*q["box"][3]<=.02
        for name,out in r["modes"].items():
            out["correct"]=clean(out["prediction"])==clean(q["answer"])
            keep=out["kept"] if name!="full" else list(range(576))
            out["coverage"]=round(float(weights[keep].sum()/weights.sum()),8)
            out["blank"]=int((area[keep]==0).sum())
    return dict(image=pair["image"],size=list(size),rows=outputs)


def check_dev(i,entry):
    old=read(Path("examples/image-transfer/records.json"))[i]
    for a,b in zip(old["rows"],entry["rows"],strict=True):
        x,y=a["modes"]["joint"],b["modes"]["joint"]
        if (a["qid"],a["k"])!=(b["qid"],b["k"]) or any(
                x[k]!=y[k] for k in ("ids","kept","links","swaps")):
            raise RuntimeError("Frozen joint baseline failed to replay")


def run(phase,out,head_path):
    pairs,folder,budgets,head,design=setup(phase,head_path)
    cfg=Policy(**head["config"])
    out.mkdir(parents=True,exist_ok=True)
    meta,path=out/"design.json",out/"records.json"
    if meta.exists() and read(meta)!=design:
        raise RuntimeError("Incompatible run folder")
    if path.exists() and not meta.exists():
        raise RuntimeError("Missing saved design")
    save(meta,design)
    entries=read(path) if path.exists() else []
    if [p["image"] for p in entries]!=[p["image"] for p in pairs[:len(entries)]]:
        raise RuntimeError("Invalid resume order")
    if len(entries)==len(pairs):
        return
    runner=DetailRunner()
    for i in range(len(entries),len(pairs)):
        p=pairs[i]
        image=image_for(p,folder)
        result=infer(runner,image,[x["question"] for x in p["items"]],
                     head["weights"],cfg,budgets[2*i:2*i+2])
        row=grade(result,p,image.size)
        # Round-trip tuples before checking the earlier JSON archive.
        if phase=="dev":
            import json
            check_dev(i,json.loads(json.dumps(row)))
        entries.append(row)
        save(path,entries)
        print(phase,len(entries),"of",len(pairs),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("dev","hold"))
    parser.add_argument("--head",type=Path,default=STUDY/"head.json")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    run(args.phase,args.out or Path("runs/detail")/args.phase,args.head)
