"""Post-hoc readout sensitivity. Do not change the frozen half-precision results."""
import argparse
import json
from pathlib import Path

import numpy as np

from .temporal_data import ROOT,sources
from .temporal_results import audit,check,load

MODES=("dual","project")
FOLDER=ROOT/"fresh"


def summary(meta,data,results,inputs=None):
    before,after=[],[]
    rescored={m:0 for m in MODES}
    ties=0
    gains=losses=0
    i=0
    for k,(src,pair) in enumerate(zip(meta["inputs"],data,strict=True)):
        for j,(q,r) in enumerate(zip(src["items"],pair["rows"],strict=True)):
            rec=results[i]
            i+=1
            check(rec["source"]==src["source"] and rec["index"]==j,"Order mismatch")
            prior=r["modes"]
            old=prior["dual"]["pred"]!=prior["project"]["pred"]
            if old:
                before.append(i)
                ties+=any(x["logits"].count(max(x["logits"]))>1 for x in (prior[m] for m in MODES))
            for m in MODES:
                d=rec[m]
                check(len(d["scores"])==len(q["choices"]) and np.isfinite(d["scores"]).all() and
                      np.max(np.abs(np.subtract(d["scores"],prior[m]["logits"])))<.04 and
                      d["pred"]==q["choices"][np.argmax(d["scores"])] and
                      type(d["correct"])==bool,"Readout mismatch")
                if inputs is not None:
                    check(d["correct"]==(d["pred"]==inputs[k]["items"][j]["label"]),"Regrading")
                rescored[m]+=d["correct"]
            if rec["dual"]["pred"]!=rec["project"]["pred"]:
                after.append(i)
                gains+=int(rec["project"]["correct"] and not rec["dual"]["correct"])
                losses+=int(rec["dual"]["correct"] and not rec["project"]["correct"])
    check(i==len(results)==500,"Missing decisions")
    return dict(n=i,correct=rescored,changed_before=before,changed_after=after,tied_before=ties,
                both_changed=sorted(set(before)&set(after)),gain=gains,loss=losses)


def compute(meta,data):
    import torch
    from .benchmark import save
    from .evidence import Plan
    from .media import VideoRunner,frames_for
    from .order_probe import END
    from .temporal_study import features
    from .video_study import verify_assets
    check(verify_assets()==meta["asset"],"Model and data checksums")
    audit(meta,data,load(FOLDER)[2],True)
    texts=sources("fresh")
    runner=VideoRunner()
    head=runner.net.lm_head
    check(head.bias is None and head.weight.dtype==torch.float16,"Unexpected lm_head")
    out=Path("runs/temporal/readout")
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    with torch.inference_mode():
        weights={}
        for a in "ABCD":
            code=runner.tok.encode(" "+a,add_special_tokens=False)
            check(len(code)==1,"Unexpected option token")
            weights[a]=head.weight[code[0]].double().cpu().numpy()
        for i,(p,src) in enumerate(zip(data,texts,strict=True)):
            path=out/(p["source"]+".json")
            if path.exists():
                records.extend(json.loads(path.read_bytes()))
                continue
            frames,times=frames_for(p["source"])
            v=runner.encode(frames)[0]
            block=[]
            for j,(r,q) in enumerate(zip(p["rows"],src["items"],strict=True)):
                check(times==r["times"],"Sampling")
                rec=dict(source=p["source"],index=j)
                ids,_=runner.prompt(q["question"]+END,times)
                choice=Plan(r["kept"],r["swaps"],r["links"],None,None)
                letters=q["choices"]
                for m in MODES:
                    x,_=features(v,choice,m)
                    hidden=[]
                    def watch(_module,args):
                        hidden.append(args[0][0,-1].detach().clone())
                    hook=head.register_forward_pre_hook(watch)
                    try:
                        pred,actual=runner.predict(runner.inputs(ids,x,choice.kept),letters)
                    finally:
                        hook.remove()
                    check(len(hidden)==1 and actual==r["modes"][m]["logits"] and
                          pred==r["modes"][m]["pred"],"Half-precision replay differs")
                    h=hidden[0].double().cpu().numpy()
                    scores=[float(weights[a]@h) for a in letters]
                    new=letters[int(np.argmax(scores))]
                    rec[m]=dict(pred=new,scores=scores,correct=new==q["label"])
                block.append(rec)
            save(path,block)
            records.extend(block)
            if (i+1)%5==0:
                print(i+1,"of",len(data),flush=True)
    stats=summary(meta,data,records,texts)
    save(FOLDER/"readout.json",dict(summary=stats,rows=records))
    return stats


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compute",action="store_true")
    args=p.parse_args()
    meta,data,timing=load(FOLDER)
    if args.compute:
        result=compute(meta,data)
    else:
        audit(meta,data,timing)
        payload=json.loads((FOLDER/"readout.json").read_bytes())
        result=summary(meta,data,payload["rows"])
        check(payload["summary"]==result,"Readout summary mismatch")
    print(result)
