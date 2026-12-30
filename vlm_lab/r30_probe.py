"""Supplementary score diagnostics. No threshold or parameter is fitted here."""
import argparse
from pathlib import Path
import numpy as np
from .r30_results import PUBLIC,load,lines,check,dump,verify
from .r30_study import BASE


def diagnose(entries,rows):
    selections=sum(r["sides"][0][0]["positions"]!=r["sides"][1][0]["positions"] for r in rows)
    result=dict(n=len(rows),changed_grid=int(selections),scores={})
    labels=np.asarray([d["labels"] for d in entries])
    for k in BASE:
        z=np.array([[a[0]["scores"][k] for a in r["sides"]] for r in rows])
        gray=np.array([r["gray"]["scores"][k] for r in rows])
        margin=np.diff(np.sort(z,axis=2),axis=2)[:,:,-1]
        # Max pairwise score contrast that changes between views, ignoring additive shifts.
        shift=np.ptp(z[:,1]-z[:,0],axis=-1)
        pred=z.argmax(2)
        other=(pred!=labels[:,0,None])&(pred!=labels[:,1,None])
        correct_rank=(z[np.arange(len(rows)),0,labels[:,0]]-z[np.arange(len(rows)),0,labels[:,1]]
                     -z[np.arange(len(rows)),1,labels[:,0]]+z[np.arange(len(rows)),1,labels[:,1]])
        result["scores"][k]=dict(equal_contrasts=int((shift==0).sum()),
                shift_median=round(float(np.median(shift)),6),gap_median=round(float(np.median(margin)),6),
                gray_agree=int((pred==gray.argmax(1)[:,None]).sum()),
                third_both=int(other.all(1).sum()),ties=int((margin==0).sum()),
                aligned=int((correct_rank>0).sum()),neutral=int((correct_rank==0).sum()),
                opposed=int((correct_rank<0).sum()))
    return result


def compute():
    out={}
    prior=load(Path("examples/correctness/plan.json"))["inputs"]["test"]
    prior_stems={d[0] for v in prior for d in v[3]}
    for phase in ("dev","confirm"):
        inputs=load(PUBLIC/(phase+"_inputs.json"))["rows"]
        rows=lines(PUBLIC/(phase+".jsonl"))
        out[phase]={}
        for g,a in dict(move=[0],side=[1],controlled=[0,1],natural=[2],all=[0,1,2]).items():
            idx=[i for i,d in enumerate(inputs) if d["group"] in a]
            out[phase][g]=diagnose([inputs[i] for i in idx],[rows[i] for i in idx])
            out[phase][g]["prior_confirmation_stems"]=sum(inputs[i]["stem"] in prior_stems for i in idx)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--build",action="store_true")
    a=p.parse_args()
    verify()
    result=compute()
    if a.build:
        dump(PUBLIC/"diagnostic.json",result)
    check(load(PUBLIC/"diagnostic.json")==result,"Changed score diagnosis")
    print("R30 score contrasts verified",result["confirm"]["controlled"]["scores"]["correct"])
