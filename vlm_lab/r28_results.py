"""CPU recomputation, including the development choice and source-level intervals."""
import argparse
import json
from pathlib import Path
import numpy as np
from .r27_results import check,load,lines
from .r28_data import OUT,PUBLIC,ROOT,history,dump
from .r28_choice import development,divergence
from .r28_study import TIMED,GROUPS,versions,digest
from .temporal_data import fingerprint

METHODS=("full","drop","legacy","early","compact","reuse","uniform","retain")
SEED=2801


def clustered(effect,counts):
    counts=np.asarray(counts,dtype=int)
    x=np.asarray(effect,dtype=float)
    check(x.ndim==2 and len(x)==counts.sum() and counts.min()>=1,"Clustering")
    sums=np.add.reduceat(x,np.r_[0,counts.cumsum()[:-1]],axis=0)
    rng=np.random.default_rng(SEED)
    draws=[]
    for _ in range(20):
        ix=rng.integers(len(counts),size=(500,len(counts)))
        draws.append(100*sums[ix].sum(1)/counts[ix].sum(1)[:,None])
    return np.percentile(np.concatenate(draws),[2.5,97.5],axis=0).T.round(4).tolist()


def tiles(kept):
    return len({(i//64,i%64//16,i%8//2) for i in kept})


def validate(groups,plan,stamp):
    check(plan["code"]==versions(),"Frozen source code mismatch")
    hashes,frames=history()
    frames.update(x["frames"] for x in lines(Path("examples/changes/scores.jsonl")))
    for group,_,n,total in GROUPS:
        rows=groups[group]
        idx=plan[group]["inputs"]
        check(n==len(rows)==len(idx)==len(set(r[0] for r in idx)),"Source count")
        check([r[0] for r in idx]==sorted(r[0] for r in idx),"Source order")
        check(sum(len(r["answers"]) for r in rows)==total,"Question count")
        for r,ref in zip(rows,idx,strict=True):
            check([r["source"],r["sha"],r["frames"]]==ref and r["plan"]==stamp,"Stale results")
            check(r["sha"] not in hashes and r["frames"] not in frames,"Seen video or frames")
            hashes.add(r["sha"])
            frames.add(r["frames"])
            items=r["answers"]
            check(len(items) in ((3,4) if group=="video" else (1,)),"Questions per video")
            check(len({a["qid"] for a in items})==len(items),"Repeated question")
            for j,a in enumerate(items):
                for k in ("old","new"):
                    s=a[k]
                    check(s==sorted(set(s)) and len(s)==176 and min(s)>=0 and max(s)<512,
                          "Invalid selection")
                check(tiles(a["new"])==128,"Coverage missing")
                methods=set(METHODS)
                if group=="video":
                    methods.add("swap")
                    other=items[(j+1)%len(items)]["new"]
                    check(a["swapped"]==digest(other),"Mismatched question control")
                    if other==a["new"]:
                        check(a["scores"]["retain"]==a["scores"]["swap"],"Same indices, different scores")
                check(a["label"] in range(3) and set(a["scores"])==methods,"Methods or label")
                check(all(len(z)==3 and np.isfinite(z).all() for z in a["scores"].values()),"Logits")


def evaluate(rows):
    counts=np.array([len(r["answers"]) for r in rows])
    items=[a for r in rows for a in r["answers"]]
    y=np.array([a["label"] for a in items])
    methods=METHODS+(("swap",) if "swap" in items[0]["scores"] else ())
    logits={k:np.array([a["scores"][k] for a in items]) for k in methods}
    pred={k:v.argmax(1) for k,v in logits.items()}
    h={k:(v==y).astype(int) for k,v in pred.items()}
    agree={k:(v==pred["full"]).astype(int) for k,v in pred.items()}
    missed=(h["full"]==1)&(h["drop"]==0)
    stats={}
    for k in methods:
        macro=np.add.reduceat(h[k],np.r_[0,counts.cumsum()[:-1]])/counts
        stats[k]=dict(correct=int(h[k].sum()),pct=round(100*float(h[k].mean()),4),
                      macro=round(100*float(macro.mean()),4),agree=int(agree[k].sum()),
                      restored=int(h[k][missed].sum()),
                      kl=round(float(divergence(logits["full"],logits[k]).mean()),8))
    pairs=[("retain",k) for k in methods if k!="retain"]
    pairs.extend([("reuse","drop"),("early","drop"),("reuse","compact")])
    changes={}
    diff=[]
    for a,b in pairs:
        d=h[a]-h[b]
        diff.append(d)
        changes[a+"-"+b]=dict(pp=round(100*float(d.mean()),4),gain=int((d>0).sum()),
                              loss=int((d<0).sum()),changed=int((pred[a]!=pred[b]).sum()))
    d=agree["retain"]-agree["drop"]
    diff.append(d)
    changes["agreement"]=dict(pp=round(100*float(d.mean()),4))
    for entry,ci in zip(changes.values(),clustered(np.column_stack(diff),counts),strict=True):
        entry["ci"]=ci
    out=dict(sources=len(rows),n=len(y),scores=stats,paired=changes,missed=int(missed.sum()),
             old_tiles=round(float(np.mean([tiles(a["old"]) for a in items])),3),
             overlap=round(float(np.mean([len(set(a["new"])&set(a["old"])) for a in items])),3))
    # Post-scoring diagnostic. No reference label or full prediction enters selection.
    was=h["drop"].astype(bool)
    now=h["retain"].astype(bool)
    full=h["full"].astype(bool)
    out["audit"]=dict(drop_only_vs_full=int((was&~full).sum()),
                      loss_full_wrong=int((was&~now&~full).sum()),
                      loss_repeats_full=int((was&~now&(pred["retain"]==pred["full"])).sum()),
                      loss_full_right=int((was&~now&full).sum()),
                      gain_full_wrong=int((~was&now&~full).sum()))
    if "swap" in methods:
        out["same_video_overlap"]=round(float(np.mean([
            len(set(a["new"])&set(r["answers"][(j+1)%len(r["answers"])]["new"]))
            for r in rows for j,a in enumerate(r["answers"])])),3)
    return out


def timing(trials,video):
    check(len(trials)==20 and [t["sha"] for t in trials]==[r["sha"] for r in video[:20]],"Timing sources")
    x=np.asarray([[[run[k] for k in TIMED] for run in a["trials"]] for a in trials])
    check(x.shape==(20,3,5) and x.min()>0 and np.isfinite(x).all(),"Bad timing")
    med=np.median(x,axis=1)
    change=100*(med[:,[-1]]/med-1.)
    return dict(ms=dict(zip(TIMED,np.median(med,axis=0).round(4).tolist())),
                paired_change_pct=dict(zip(TIMED[:-1],np.median(change[:,:-1],axis=0).round(4).tolist())),
                faster=dict(zip(TIMED[:-1],(change[:,:-1]<0).sum(0).tolist())))


def compute(plan,stamp,dev,groups,trials):
    d=development(dev)
    check(plan["selected"]==d["selected"]=="region","Candidate drift")
    validate(groups,plan,stamp)
    summary={group:evaluate(rows) for group,rows in groups.items()}
    summary["development"]=d
    summary["speed"]=timing(trials,groups["video"])
    p=summary["video"]["paired"]
    summary["eligible"]=bool(p["retain-drop"]["pp"]>=2 and p["retain-drop"]["ci"][0]>0
         and p["retain-legacy"]["pp"]>=0 and summary["speed"]["paired_change_pct"]["drop"]<=5)
    return summary


def archive():
    groups={}
    for group,name,n,_ in GROUPS:
        records=[load(OUT/group/f"{i}.json") for i in range(n)]
        check(fingerprint(ROOT/name)==load(OUT/"plan.json")[group]["manifest"],"Input manifest changed")
        for row,r in zip(load(ROOT/name),records,strict=True):
            for q,a in zip(row["questions"],r["answers"],strict=True):
                check(q["id"]==a["qid"] and q["answer_id"]==a["label"],"Raw label mismatch")
        groups[group]=records
    dev=[load(OUT/"dev"/f"{i}.json") for i in range(128)]
    trials=[load(OUT/"times"/f"{i}.json") for i in range(20)]
    plan=load(OUT/"plan.json")
    result=compute(plan,fingerprint(OUT/"plan.json"),dev,groups,trials)
    for name,value in (("summary",result),("plan",plan),("times",trials)):
        dump(PUBLIC/(name+".json"),value)
    for name,rows in dict(groups,development=dev).items():
        (PUBLIC/(name+".jsonl")).write_text("".join(json.dumps(r,sort_keys=True,
                                         allow_nan=False)+"\n" for r in rows),"utf8")


def verify():
    groups={group:lines(PUBLIC/(group+".jsonl")) for group,_,_,_ in GROUPS}
    plan=PUBLIC/"plan.json"
    result=compute(load(plan),fingerprint(plan),lines(PUBLIC/"development.jsonl"),groups,load(PUBLIC/"times.json"))
    check(result==load(PUBLIC/"summary.json"),"Summary does not match records")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--build",action="store_true")
    if p.parse_args().build:
        archive()
    summary=verify()
    print("R28 verified: 470 development, 710 video, 176 transfer and 300 timed calls.")
    for group in ("video","objects"):
        print(group,summary[group]["paired"]["retain-drop"])
    print("Eligible:",summary["eligible"])
