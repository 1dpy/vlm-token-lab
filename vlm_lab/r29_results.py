"""Rebuild all conclusions from numeric scores, paired by source. CPU only."""
from pathlib import Path
import argparse
import json
import numpy as np

from .r29_data import ROOT,OUT,PUBLIC,SIZES,history,load,lines,check,dump
from .r29_fit import GRID,MODELS,nll
from .r29_study import TIMED,AREAS,versions,descriptor
from .temporal_data import fingerprint

SEED=2901
METHODS=(*TIMED,*[m for m in MODELS if m!="correct"],"mismatch")


def interval(values,counts):
    """Resample source totals, retaining every question from each sampled video."""
    x=np.array(values,dtype=float)
    n=np.array(counts)
    check(x.ndim==2 and len(x)==sum(n) and min(n)>0,"Cluster shape")
    total=np.add.reduceat(x,np.r_[0,n.cumsum()[:-1]],axis=0)
    rng=np.random.default_rng(SEED)
    draws=[]
    for _ in range(20):
        idx=rng.integers(len(n),size=(500,len(n)))
        draws.append(100*total[idx].sum(1)/n[idx].sum(1)[:,None])
    return np.percentile(np.vstack(draws),[2.5,97.5],axis=0).T.round(4).tolist()


def difference(candidate,base,full,y):
    now=candidate==y
    was=base==y
    gain,loss=now&~was,was&~now
    return dict(gain=int(gain.sum()),loss=int(loss.sum()),changed=int((candidate!=base).sum()),
                wrong_switch=int((~was&~now&(candidate!=base)).sum()),
                gain_full_right=int((gain&(full==y)).sum()),loss_full_wrong=int((loss&(full!=y)).sum()),
                loss_copies_full=int((loss&(candidate==full)).sum()),
                pp=round(100*float(now.mean()-was.mean()),4))


def paired(scores,y,counts,pairs):
    y=np.array(y)
    pred={k:np.asarray(v).argmax(1) for k,v in scores.items()}
    hit={k:(v==y).astype(int) for k,v in pred.items()}
    d=[hit[a]-hit[b] for a,b in pairs]
    stats={}
    for k,v in hit.items():
        macro=np.add.reduceat(v,np.r_[0,np.cumsum(counts)[:-1]])/counts
        stats[k]=dict(hits=int(v.sum()),pct=round(float(v.mean()*100),4),
                      macro=round(float(macro.mean()*100),4),
                      agree=int((pred[k]==pred["full"]).sum()),nll=round(nll(np.asarray(scores[k]),y),6))
    changes={}
    for (a,b),ci in zip(pairs,interval(np.column_stack(d),counts),strict=True):
        changes[a+"-"+b]=dict(**difference(pred[a],pred[b],pred["full"],y),ci=ci)
    return dict(n=len(y),sources=len(counts),stats=stats,paired=changes)


def historical(name):
    rows=lines(Path("examples/retention")/(name+".jsonl"))
    items=[a for r in rows for a in r["answers"]]
    pred={k:np.argmax([a["scores"][k] for a in items],axis=1) for k in ("full","drop","retain")}
    return dict(n=len(items),**difference(pred["retain"],pred["drop"],pred["full"],
                                          np.array([a["label"] for a in items])))


def rotations(items,y,counts):
    metrics={}
    for k in ("retain","correct"):
        raw=np.array([[a["scores"][k],*(t[k] for t in a["turns"])] for a in items])
        check(raw.shape==(len(y),3,3) and np.isfinite(raw).all(),"Rotation scores")
        pred=(raw.argmax(2)+np.arange(3))%3
        corr=(pred==y[:,None])
        metrics[k]=dict(hits=corr.sum(0).tolist(),stable=int((pred==pred[:,[0]]).all(1).sum()),
                        all_right=int(corr.all(1).sum()),pct=round(float(100*corr.mean()),4))
        if k=="retain":
            baseline=corr.mean(1)
    d=corr.mean(1)-baseline
    metrics.update(pp=round(float(d.mean()*100),4),ci=interval(d[:,None],counts)[0])
    return metrics


def timing(times,rows,stamp):
    check(len(times)==20 and all(t["plan"]==stamp and r["sha"]==t["sha"]
          for t,r in zip(times,rows[:20],strict=True)),"Timing order")
    x=np.asarray([[[r[k] for k in TIMED] for r in t["trials"]] for t in times])
    check(x.shape==(20,3,5) and x.min()>0 and np.isfinite(x).all(),"Timing records")
    result={}
    med=np.median(x,axis=1)
    idx=np.random.default_rng(SEED).integers(20,size=(10000,20))
    for j,k in enumerate(TIMED):
        cost=100*(med[:,-1]/med[:,j]-1)
        result[k]=dict(ms=round(float(np.median(med[:,j])),4),change=round(float(np.median(cost)),4),
                       ci=np.percentile(np.median(cost[idx],axis=1),[2.5,97.5]).round(4).tolist())
    return result


def validate(plan,stamp,train,rows):
    check(plan["code"]==versions(),"Changed code or protocol")
    hashes,frames=history()
    ids=set()
    seen,menus=set(),set()
    tags=[]
    for split,n in SIZES.items():
        entries=plan["inputs"][split]
        check(len(entries)==n,"Partition sizes")
        for i,(uid,h,s,tag) in enumerate(entries):
            check(h not in hashes and s not in frames and uid not in ids,"Source collision")
            ids.add(uid)
            hashes.add(h)
            frames.add(s)
            check(3<=len(tag)<=6,"Question count")
            for a,b,flag,area in tag:
                check(int(a,16)%5==0 if flag else int(a,16)%5!=0,"Holdout tag")
                check(area in range(len(AREAS)),"Area")
            if split!="test":
                check([uid,h,s,len(tag)]==train[split][i] and not any(d[2] for d in tag),"Training source")
                seen.update(d[0] for d in tag)
                menus.update(d[1] for d in tag)
                continue
            r=rows[i]
            check([uid,h,s,stamp]==[r[k] for k in ("source","sha","frames","plan")],"Pairing")
            check(r["wrong_source"]==rows[(i+1)%n]["sha"],"Control source")
            check(len(tag)==len({a["qid"] for a in r["answers"]})==len(r["answers"]),"Test ID")
            for a in r["answers"]:
                check(a["label"] in range(3) and len(a["positions"])==64 and set(a["scores"])==set(METHODS),
                      "Answer metadata")
                x=np.asarray(list(a["scores"].values()))
                check(x.shape==(len(METHODS),3) and np.isfinite(x).all(),"Malformed scores")
            tags+=tag
    check(len(rows)==224 and len(tags)==969 and sum(r[3] for r in train["fit"])==1089,"Sample size")
    return seen,menus,tags


def development(train,diag):
    scores=train["scores"].copy()
    check(tuple(train["grid"])==GRID and len(diag["records"])==len(train["dev"])==64,"Development design")
    for k in MODELS:
        rec=train["selection"][k]
        check(rec["index"]==min(range(len(GRID)),key=lambda j:(rec["loss"][j],-GRID[j])),
              "Development decision")
        check(abs(nll(np.asarray(scores[k]),train["labels"])-min(rec["loss"]))<1e-8,"Development loss")
    q=[]
    for a,b in zip(diag["records"],train["dev"],strict=True):
        check([a["source"],a["sha"],len(a["scores"])]==[b[0],b[1],b[3]] and a["ms"]>0,"Dev match")
        q+=a["scores"]
    scores["qwen"]=q
    check(all(np.asarray(z).shape==(265,3) and np.isfinite(z).all() for z in scores.values()),"Dev scores")
    out=paired(scores,train["labels"],[r[3] for r in train["dev"]],
               [("correct","retain"),("qwen","full"),("correct","kept")])
    return dict(**out,peak_mib=round(diag["peak"]/2**20,2),
                tokens=sorted(set(r["tokens"] for r in diag["records"])),
                ms=round(float(np.median([r["ms"] for r in diag["records"]])),3))


def compute(plan,stamp,train,diag,rows,times):
    seen,menus,tags=validate(plan,stamp,train,rows)
    items=[a for r in rows for a in r["answers"]]
    counts=[len(r["answers"]) for r in rows]
    group=np.repeat(np.arange(len(rows)),counts)
    y=np.array([a["label"] for a in items])
    scores={k:np.array([a["scores"][k] for a in items]) for k in METHODS}
    pairs=[("correct",k) for k in METHODS if k!="correct"]+[
        ("retain","drop"),("retain","reuse"),("plain","retain"),("context","retain"),("text","retain")]
    test=paired(scores,y,counts,pairs)
    subsets={"unseen":[d[0] not in seen for d in tags],"held":[bool(d[2]) for d in tags],
             "new_menu":[d[1] not in menus for d in tags],"seen":[d[0] in seen for d in tags]}
    subsets.update({k:[d[3]==j for d in tags] for j,k in enumerate(AREAS)})
    bands={}
    for name,mask in subsets.items():
        n=np.bincount(group[mask])
        bands[name]=paired({k:scores[k][mask] for k in ("full","retain","correct","kept","mismatch","text","plain")},
                           y[mask],n[n>0],[("correct","retain"),("correct","kept"),("correct","mismatch"),
                                           ("plain","retain")])
    speed=timing(times,rows,stamp)
    p=test["paired"]
    main=p["correct-retain"]
    eligible=(main["pp"]>=2 and main["ci"][0]>0 and p["correct-drop"]["pp"]>=0
              and p["correct-reuse"]["pp"]>=0 and bands["unseen"]["paired"]["correct-retain"]["pp"]>=0
              and speed["retain"]["change"]<=5)
    evidence=all(p["correct-"+k]["ci"][0]>0 for k in ("kept","mismatch"))
    return dict(r28={k:historical(k) for k in ("video","objects")},development=development(train,diag),
                test=test,groups=bands,speed=speed,rotation=rotations(items,y,counts),
                prior_stems=len(seen),test_stems=len({d[0] for d in tags}),
                unseen_stems=len({d[0] for d in tags}-seen),eligible=eligible,evidence=evidence)


def archive():
    plan=load(OUT/"plan.json")
    rows=[load(OUT/"test"/f"{i}.json") for i in range(224)]
    times=[load(OUT/"times"/f"{i}.json") for i in range(20)]
    check(plan["manifest"]["test"]==fingerprint(ROOT/"test.json"),"Sample changed")
    for r,record,entry in zip(load(ROOT/"test.json"),rows,plan["inputs"]["test"],strict=True):
        for q,a,d in zip(r["questions"],record["answers"],entry[3],strict=True):
            check(descriptor(q)==d and q["id"]==a["qid"] and q["answer_id"]==a["label"],"Raw match")
    check(plan["training"]==fingerprint(OUT/"training.json"),"Training changed")
    train=load(OUT/"training.json")
    diag=load(OUT/"diagnostic.json")
    summary=compute(plan,fingerprint(OUT/"plan.json"),train,diag,rows,times)
    for k,v in dict(plan=plan,training=train,diagnostic=diag,times=times,summary=summary).items():
        dump(PUBLIC/(k+".json"),v)
    (PUBLIC/"video.jsonl").write_text("".join(json.dumps(r,sort_keys=True,allow_nan=False)+"\n"
                                            for r in rows),"utf8")


def verify():
    p=PUBLIC/"plan.json"
    check(load(p)["training"]==fingerprint(PUBLIC/"training.json"),"Training mismatch")
    result=compute(load(p),fingerprint(p),load(PUBLIC/"training.json"),load(PUBLIC/"diagnostic.json"),
                   lines(PUBLIC/"video.jsonl"),load(PUBLIC/"times.json"))
    check(result==load(PUBLIC/"summary.json"),"Recomputed metrics differ")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--build",action="store_true")
    if parser.parse_args().build:
        archive()
    result=verify()
    print("R29 verified. 1089 fit, 265 development, 969 confirmation, 300 timed runs.")
    print(result["test"]["paired"]["correct-retain"])
    print("Eligible",result["eligible"],"Evidence",result["evidence"])
