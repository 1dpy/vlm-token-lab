"""CPU-only audit. A statistical unit is one original/contrast pair, never a rotation."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import numpy as np
from .r30_data import PUBLIC,OUT,ROOT,N,GROUPS,history,load,lines,dump,check
from .r30_audit import MANIFEST,records
from .r30_study import BASE,EXTRA,WEIGHT,methods,versions,timing_ids

SEED=3001


def stamp(d):
    return sha256((json.dumps(d,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n").encode()).hexdigest()


def pct(x):
    return round(float(np.mean(x))*100,4)


def interval(x):
    return np.percentile(x,[2.5,97.5]).round(4).tolist()


def sample_ids(groups):
    rng=np.random.default_rng(SEED)
    return np.concatenate([rng.choice(np.flatnonzero(groups==k),size=(10000,int((groups==k).sum())))
                           for k in np.unique(groups)],axis=1)


def ci(x,ix):
    return interval(100*np.asarray(x,dtype=float)[ix].mean(1))


def decode(scores):
    a=np.asarray(scores)
    check(a.ndim==4 and a.shape[1:]==(2,3,3) and np.isfinite(a).all(),"Need two sides, three orders and logits")
    return (a.argmax(-1)+np.arange(3))%3


def changes(pred,labels):
    hit=pred==labels
    check(hit.shape==labels.shape and pred.shape[1]==2 and np.all(labels[:,0]!=labels[:,1]),"Opposite labels")
    first,last=hit.T
    both=first&last
    flip=pred[:,0]!=pred[:,1]
    wrong=~(first|last)
    check(not (both&~flip).any(),"Cannot be right twice with unchanged answer")
    return dict(both=both,acc=hit.mean(1),first=first,last=last,flip=flip,
                first_only=first&~last,last_only=~first&last,neither=wrong,
                swapped=(pred==labels[:,::-1]).all(1),stuck_wrong=wrong&~flip)


def comparison(x,y,ix):
    result={}
    for k in ("both","acc","flip"):
        d=x[k].astype(float)-y[k]
        result[k]=dict(pp=pct(d),ci=ci(d,ix))
    result.update(gain=int((x["both"]&~y["both"]).sum()),loss=int((y["both"]&~x["both"]).sum()))
    return result


def evaluate(pred,y,ix):
    x=changes(pred[:,:,0],y)
    n=len(y)
    out={k:int(v.sum()) for k,v in x.items() if k!="acc"}
    out["hits"]=out["first"]+out["last"]
    for k in ("acc","both","flip"):
        out[k+"_pct"]=pct(x[k])
        out[k+"_ci"]=ci(x[k],ix)
    den=x["first"][ix].sum(1)
    ok=den>0
    out["conditional_pct"]=round(100*out["both"]/out["first"],4) if out["first"] else None
    out["conditional_ci"]=interval(100*x["both"][ix].sum(1)[ok]/den[ok]) if ok.any() else None
    hit=pred==y[:,:,None]
    all_both=hit.all(1)
    out.update(orders=all_both.sum(0).tolist(),rotated_pct=pct(all_both),
               all_orders=int(all_both.all(1).sum()),stable_sides=int((pred==pred[:,:,[0]]).all(2).sum()),
               rotation_acc=pct(hit),stable_pairs=int((pred==pred[:,:,[0]]).all((1,2)).sum()))
    check(out["first_only"]+out["last_only"]+out["neither"]+out["both"]==n,"Error cells")
    return out,x


def group_summary(inputs,rows,keys):
    n=len(inputs)
    g=np.array([r["group"] for r in inputs])
    ix=sample_ids(g)
    y=np.array([r["labels"] for r in inputs])
    result=dict(n=n,stems=len({r["stem"] for r in inputs}),stats={},paired={})
    by={}
    for m in keys:
        pred=decode([[[z["scores"][m] for z in side] for side in r["sides"]] for r in rows])
        out,by[m]=evaluate(pred,y,ix)
        gray=np.argmax([r["gray"]["scores"][m] for r in rows],axis=1)
        ghit=gray[:,None]==y
        check(not ghit.all(1).any(),"Gray prior differs across identical prompts")
        out.update(gray_hits=int(ghit.sum()),gray_acc=pct(ghit),gray_both=0,gray_ci=ci(ghit.mean(1),ix))
        result["stats"][m]=out
    for m in keys:
        if m!="correct":
            result["paired"]["correct-"+m]=comparison(by["correct"],by[m],ix)
    if EXTRA in keys:
        result["paired"][EXTRA+"-correct"]=comparison(by[EXTRA],by["correct"],ix)
    return result


def validate(phase,data,plan,rows):
    count=N[phase]
    entries=data["rows"]
    check(len(rows)==len(entries)==count*3,"Partition size")
    check(plan["code"]==versions() and plan["inputs"]==stamp(data) and plan["params"]==WEIGHT
          and plan["manifest"]==MANIFEST,"Frozen plan changed")
    locked=stamp(plan)
    keys=methods(plan["extra"])
    check(Counter(d["group"] for d in entries)=={i:count for i in range(3)},"Missing group")
    check(all(v["at_most_25"]==0 for v in data["screen"].values()),"Near duplicates")
    ids={s[0] for d in entries for s in d["sources"]}
    check(set(data["adjustments"])<=ids,"Unknown frame adjustment")
    for i,(d,r) in enumerate(zip(entries,rows,strict=True)):
        check(r["index"]==i and r["plan"]==locked and r["prompt"]==d["prompt"],"Pair identity")
        check(sorted(set(d["labels"]))==sorted(d["labels"]) and len(d["labels"])==2
              and set(d["labels"])<={0,1,2},"Bad labels")
        check(len(d["sources"])==(2 if d["group"]==2 else 1),"Source count")
        check(d["sources"][0][2]!=d["second"],"Identical sides")
        if d["group"]==2:
            check(d["second"]==d["sources"][1][2],"Natural contrast")
        if d["group"]==0:
            check(len(d["centers"])==2 and abs(np.diff(d["centers"])[0])>=.299998,"Motion bounds")
        if d["group"]==1:
            check(len(d["centers"])==1 and abs(d["centers"][0]-.5)>=.199999,"Position bounds")
        check(len(r["sides"])==2 and all(len(x)==3 for x in r["sides"]),"Rotations")
        for z in [r["gray"]]+sum(r["sides"],[]):
            check(set(z["scores"])==set(keys) and len(z["positions"])==len(z["old"])==64,"Methods")
            a=np.asarray(list(z["scores"].values()))
            check(a.shape==(len(keys),3) and np.isfinite(a).all(),"Scores")
    return keys


def sections(data,rows,keys):
    all_rows=data["rows"]
    out={}
    for name,groups in (("move",[0]),("side",[1]),("natural",[2]),("controlled",[0,1]),("all",[0,1,2])):
        indices=[i for i,d in enumerate(all_rows) if d["group"] in groups]
        def take(ix):
            return group_summary([all_rows[i] for i in ix],[rows[i] for i in ix],keys)
        out[name]=take(indices)
        ok=[i for i in indices if not any(v[0] in data["adjustments"] for v in all_rows[i]["sources"])]
        if ok and len(ok)<len(indices):
            out[name]["unadjusted"]=take(ok)
    return out


def decision(total,controlled,hits):
    return total>=3 and controlled>=2 and hits>=0


def development(data,plan,rows):
    keys=validate("dev",data,plan,rows)
    check(EXTRA in keys,"Development control missing")
    groups=sections(data,rows,keys)
    def net(g,k):
        t=groups[g]["stats"]
        return t[EXTRA][k]-t["correct"][k]
    d=[net("all","both"),net("controlled","both"),net("all","hits")]
    return dict(advance=decision(*d),net=d,groups=groups)


def speed(times,items,plan,keys):
    order=timing_ids(items)
    check(len(times)==len(order)==18 and [x["index"] for x in times]==order,"Timing order")
    check(all(x["plan"]==stamp(plan) for x in times),"Timed version")
    x=np.array([[[[r[k] for k in keys] for r in side] for side in tr["trials"]] for tr in times])
    check(x.shape==(18,2,3,len(keys)) and np.isfinite(x).all() and x.min()>0,"Timing shape")
    med=np.median(x,axis=2).mean(1)
    ix=sample_ids(np.array([items[i]["group"] for i in order]))
    out={}
    for i,k in enumerate(keys):
        cost=med[:,i]
        row=dict(ms=round(float(np.median(cost)),4),ci=interval(np.median(cost[ix],1)))
        for ref in ("retain","correct","full"):
            d=100*(cost/med[:,keys.index(ref)]-1)
            row[ref]=dict(pct=round(float(np.median(d)),4),ci=interval(np.median(d[ix],1)))
        out[k]=row
    return out


def compute(root):
    data,plan,rows={}, {}, {}
    hashes,frames=history()
    ids=set()
    old=load(Path("examples/correctness/plan.json"))["inputs"]
    seen={d[0] for k in ("fit","dev") for r in old[k] for d in r[3]}
    for phase in N:
        data[phase]=load(root/(phase+"_inputs.json"))
        plan[phase]=load(root/(phase+"_plan.json"))
        rows[phase]=lines(root/(phase+".jsonl"))
        part=data[phase]["rows"]
        check(not (seen&{r["stem"] for r in part}),"Seen stem")
        seen.update(d["stem"] for d in part)
        for r in part:
            for uid,h,f in r["sources"]:
                check(uid not in ids and h not in hashes and f not in frames,"Repeated source")
                ids.add(uid)
                hashes.add(h)
                frames.add(f)
            if r["group"]!=2:
                check(r["second"] not in frames,"Transformed frame overlap")
                frames.add(r["second"])
    check(len(ids)==336,"Source coverage")
    dev=development(data["dev"],plan["dev"],rows["dev"])
    check(dev==load(root/"decision.json"),"Gate not reproducible")
    lock=plan["confirm"]
    check(lock["decision"]==stamp(dev) and lock["extra"]==dev["advance"]
          and lock["env"]==plan["dev"]["env"],"Gate or environment changed")
    keys=validate("confirm",data["confirm"],lock,rows["confirm"])
    c=sections(data["confirm"],rows["confirm"],keys)
    quality=load(root/"quality.json")
    entries=data["confirm"]["rows"]
    check(len(quality)==len(entries) and all(v[0]==r["prompt"] for v,r in zip(quality,entries)),"QA alignment")
    idx=[i for i,(_,inside) in enumerate(quality) if inside and entries[i]["group"]!=2
         and entries[i]["sources"][0][0] not in data["confirm"]["adjustments"]]
    c["interior"]=group_summary([entries[i] for i in idx],[rows["confirm"][i] for i in idx],keys)
    times=speed(load(root/"times.json"),data["confirm"]["rows"],lock,keys)
    def positive(k):
        effect=c["controlled"]["paired"][k]["both"]
        return effect["pp"]>=5 and effect["ci"][0]>0
    adopted=False
    if dev["advance"]:
        adopted=bool(positive(EXTRA+"-correct")
            and c["natural"]["stats"][EXTRA]["both"]>=c["natural"]["stats"]["correct"]["both"]
            and c["all"]["stats"][EXTRA]["hits"]>=c["all"]["stats"]["correct"]["hits"]
            and times[EXTRA]["correct"]["pct"]<=5)
    return dict(confirm=c,dev_net=dev["net"],advance=dev["advance"],adopted=adopted,
                supported=positive("correct-retain"),speed=times,calls=18*2*3*len(keys))


def archive():
    quality=[]
    for row in records()["confirm"]:
        from .r30_data import key
        boxes=np.array(row.get("boxes",[[0,0,0,0]]))
        quality.append([key(str([row["question"],row["options"]])),int(boxes.min()>=.01 and boxes.max()<=.99)])
    dump(PUBLIC/"quality.json",quality)
    for phase,n in N.items():
        for suffix in ("_inputs","_plan"):
            name=phase+suffix+".json"
            dump(PUBLIC/name,load(OUT/name))
        a=[load(OUT/phase/f"{i}.json") for i in range(3*n)]
        (PUBLIC/(phase+".jsonl")).write_text("".join(json.dumps(r,sort_keys=True,allow_nan=False)+"\n"
                                                       for r in a),"utf8")
    idx=timing_ids(load(OUT/"confirm_inputs.json")["rows"])
    dump(PUBLIC/"times.json",[load(OUT/"times"/f"{i}.json") for i in idx])
    dump(PUBLIC/"decision.json",load(OUT/"decision.json"))
    dump(PUBLIC/"summary.json",compute(PUBLIC))


def verify():
    result=compute(PUBLIC)
    check(result==load(PUBLIC/"summary.json"),"Archived result mismatch")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--build",action="store_true")
    if parser.parse_args().build:
        archive()
    s=verify()
    print("R30 verified: 36 development, 216 confirmation pairs,",s["calls"],"timed runs")
    print(s["dev_net"],s["advance"],s["adopted"],s["supported"])
    print(s["confirm"]["controlled"]["paired"]["correct-retain"])
