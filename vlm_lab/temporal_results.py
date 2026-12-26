"""Validate the temporal projection records, compute source-clustered comparisons."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .fusion_metrics import measure
from .temporal_data import ROOT,PHASES,fingerprint,prior,manifest,sources

MODES=("full","drop","dual","stop","scale","project")
SPEED=("full","dual","project")


def check(condition,message):
    if not condition:
        raise ValueError(message)


def load(folder):
    meta=json.loads((folder/"design.json").read_bytes())
    packed=folder/"records.json.gz"
    if packed.exists():
        data=json.loads(gzip.decompress(packed.read_bytes()))
    else:
        data=[json.loads(p.read_bytes()) for p in sorted(folder.glob("source-*.json"))]
    timing=folder/"timing.json"
    return meta,data,json.loads(timing.read_bytes()) if timing.exists() else []


def audit_row(row,item):
    k=row["kept"]
    check(85<=len(k)<=341 and k==sorted(set(k)) and {i//64 for i in k}==set(range(8)),"Selection")
    check(row["verified"] and len(row["times"])==8 and min(np.diff(row["times"]))>0 and
          len(row["size"])==2 and min(row["size"])>0,"Frames")
    check(len({a for a,b,s in row["links"]})==len(row["links"]),"Duplicate source")
    cross=0
    for a,b,s in row["links"]:
        check(0<=a<512 and a not in k and b in k and .599999<=s<=1.00001 and
              max(abs(a//64-b//64),abs(a%64//8-b%64//8),abs(a%8-b%8))==1,"Invalid link")
        if a//64!=b//64:
            check(cross<len(row["scales"]) and 0<=row["scales"][cross]<=1 and
                  (a%64!=b%64 or row["scales"][cross]==0),"Invalid projection")
            cross+=1
    check(cross==len(row["scales"]),"Missing projection")
    check(all(a in k and b in k and c not in k for a,b,c in row["swaps"]),"Invalid swap")
    check(tuple(row["modes"])==MODES,"Condition mismatch")
    letters=item["choices"]
    winners=set()
    for m,v in row["modes"].items():
        x=v["logits"]
        check(len(x)==len(letters) and np.isfinite(x).all() and
              v["pred"]==letters[int(np.argmax(x))] and type(v["correct"])==bool,"Invalid decision")
        if v["correct"]:
            winners.add(v["pred"])
        if m in ("scale","stop","project") and not cross:
            check(x==row["modes"]["dual"]["logits"],"Non-temporal change")
    check(len(winners)<=1 and all((v["pred"] in winners)==v["correct"]
                                 for v in row["modes"].values()),"Inconsistent grading")


def audit(meta,data,timing,local=False):
    phase=meta["phase"]
    n,count=PHASES[phase]
    check(len(data)==len(meta["inputs"])==n and sum(len(p["rows"]) for p in data)==count
          and tuple(meta["modes"])==MODES and meta["seed"]==20261228,"Incomplete study")
    for name,digest in meta["files"].items():
        check(fingerprint(Path(__file__).with_name(name))==digest,"Frozen source mismatch "+name)
    used={x for folder in ("video-dev","video-test")
          for x in json.loads((Path("examples")/folder/"design.json").read_bytes())["sources"]}
    names={p["source"] for p in data}
    check(len(names)==n and (not names&used if phase=="fresh" else names<=used),"Source overlap")
    if local:
        raw=sources(phase)
        check(manifest(raw)==meta["inputs"],"Local manifest mismatch")
    ref=prior(phase)
    for i,(p,src) in enumerate(zip(data,meta["inputs"],strict=True)):
        check(p["source"]==src["source"] and len(p["rows"])==len(src["items"])>0,"Source order")
        for j,(r,item) in enumerate(zip(p["rows"],src["items"],strict=True)):
            audit_row(r,item)
            check(item["video"]==p["source"]+("_reverse" if phase!="fresh" and j==1 else ""),
                  "Wrong video version")
            if local:
                check(all(v["correct"]==(v["pred"]==raw[i]["items"][j]["label"])
                          for v in r["modes"].values()),"Label mismatch")
            if ref is not None:
                old=ref[i]["rows"][j]
                check(ref[i]["source"]==p["source"] and r["times"]==old["times"] and
                      all(r[k]==old["modes"]["dual"][k] for k in ("kept","swaps","links")) and
                      all(old["modes"][m][k]==v for m in ("full","dual")
                          for k,v in r["modes"][m].items()),"Prior comparison mismatch")
    if phase!="fresh":
        check(not timing and all(len(p["rows"])==2 for p in data),"Incorrect paired structure")
        return
    check(len(timing)==108,"Timing count")
    for index,t in enumerate(timing):
        i,trial=index//9,(index%9)//3
        m=SPEED[(i+trial+index%3)%3]
        p=data[i]
        row=p["rows"][0]
        pred=row["modes"][m]
        check(t["source"]==p["source"] and t["mode"]==m and t["trial"]==trial and
              t["k"]==(512 if m=="full" else len(row["kept"])) and
              t["pred"]==pred["pred"] and t["logits"]==pred["logits"],"Timing replay")
        check(all(np.isfinite(t[k]) and t[k]>0 for k in ("ms","prepare","answer","mix","mib"))
              and abs(t["ms"]-t["prepare"]-t["mix"]-t["answer"])<1e-5,"Timing values")


def flatten(meta,data):
    for p,src in zip(data,meta["inputs"],strict=True):
        for i,(row,item) in enumerate(zip(p["rows"],src["items"],strict=True)):
            ref=row["modes"]["full"]["logits"]
            vals={}
            for m,v in row["modes"].items():
                x=v["logits"]
                vals[m]=dict(**v,js=measure(ref,x)["js"],tie=x.count(max(x))>1)
            yield dict(source=p["source"],index=i,dim=item["dim"],modes=vals,
                       k=len(row["kept"]),links=len(row["links"]),cross=len(row["scales"]))


def interval(values,groups,draws):
    # Same set of source indices for all comparisons. Preserve variable cluster sizes.
    sizes=np.bincount(groups)
    sums=np.bincount(groups,weights=values)
    ratios=sums[draws].sum(1)/sizes[draws].sum(1)
    lo,hi=np.percentile(ratios,[2.5,97.5])
    return dict(mean=float(np.mean(values)),low=float(lo),high=float(hi))


def summarize(meta,data,timing):
    rows=list(flatten(meta,data))
    ids=np.repeat(np.arange(len(data)),[len(p["rows"]) for p in data])
    draws=np.random.default_rng(20261228).integers(0,len(data),(10000,len(data)))
    groups=sorted({r["dim"] for r in rows})
    methods={}
    for m in MODES:
        v=[r["modes"][m] for r in rows]
        stats=dict(correct=sum(x["correct"] for x in v),tie=sum(x["tie"] for x in v),
                   same=sum(x["pred"]==r["modes"]["full"]["pred"] for x,r in zip(v,rows)),
                   js=float(np.mean([x["js"] for x in v])),
                   dims={g:sum(r["modes"][m]["correct"] for r in rows if r["dim"]==g)
                         for g in groups})
        if meta["phase"]!="fresh":
            stats.update(both=sum(a["correct"] and b["correct"] for a,b in zip(v[::2],v[1::2])),
                         changed=sum(a["pred"]!=b["pred"] for a,b in zip(v[::2],v[1::2])))
        methods[m]=stats
    contrasts={}
    for m in ("dual","scale","stop","drop","full"):
        comparisons=[(r["modes"]["project"],r["modes"][m]) for r in rows]
        diff=[a["correct"]-b["correct"] for a,b in comparisons]
        delta=[a["js"]-b["js"] for a,b in comparisons]
        contrasts["project-"+m]=dict(gain=diff.count(1),loss=diff.count(-1),
            changed=sum(a["pred"]!=b["pred"] for a,b in comparisons),
            closer=sum(d<0 for d in delta),farther=sum(d>0 for d in delta),
            js=interval(delta,ids,draws),pp=interval(np.array(diff)*100,ids,draws))
    speed={}
    for m in SPEED if timing else ():
        obs=[t for t in timing if t["mode"]==m]
        speed[m]={k:float(np.median([t[k] for t in obs])) for k in ("ms","prepare","mix","answer")}
        speed[m].update(p95=float(np.percentile([t["ms"] for t in obs],95)),
                        peak=max(t["mib"] for t in obs),n=len(obs))
    gains=[v for p in data for r in p["rows"] for v in r["scales"]]
    return dict(phase=meta["phase"],sources=len(data),questions=len(rows),
                counts={g:sum(r["dim"]==g for r in rows) for g in groups},
                kept=sum(r["k"] for r in rows),links=sum(r["links"] for r in rows),
                cross=len(gains),zero=sum(v==0 for v in gains),
                mean_ratio=float(np.mean(gains)) if gains else None,
                methods=methods,contrasts=contrasts,speed=speed)


def pack(out,meta,data,times,summary):
    out.mkdir(parents=True,exist_ok=True)
    for key,value in (("design",meta),("timing",times),("summary",summary)):
        if value:
            (out/(key+".json")).write_text(json.dumps(value,indent=2)+"\n",encoding="utf8")
    (out/"records.json.gz").write_bytes(gzip.compress(
        json.dumps(data,separators=(",",":")).encode(),mtime=0))
    with (out/"scores.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        fields=["source","index","dim","k","links","cross"]
        w.writerow(fields+["method","prediction","correct","tie","js_nat"])
        for r in flatten(meta,data):
            for m,x in r["modes"].items():
                w.writerow([r[k] for k in fields[:3]]+
                    [512 if m=="full" else r["k"],0 if m in ("full","drop") else r["links"],
                     0 if m in ("full","drop") else r["cross"],m,x["pred"],int(x["correct"]),
                     int(x["tie"]),x["js"]])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=PHASES)
    parser.add_argument("--pack",action="store_true",help="Validate and archive a new local run")
    parser.add_argument("--local",action="store_true",help="Regrade the archive against local data")
    args=parser.parse_args()
    out=ROOT/args.phase
    folder=Path("runs/temporal")/args.phase if args.pack else out
    meta,data,times=load(folder)
    check(meta["phase"]==args.phase,"Wrong split")
    audit(meta,data,times,args.pack or args.local)
    stats=summarize(meta,data,times)
    if args.pack:
        pack(out,meta,data,times,stats)
    check((meta,data,times)==load(out) and json.loads((out/"summary.json").read_bytes())==stats,
          "Archive mismatch")
    print(json.dumps(stats,indent=2))
