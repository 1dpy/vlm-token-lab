"""Experiment 11: verify the public archive or replay all local first-step scores."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .detail_results import digest,load,read,require
from .fusion_metrics import measure

MODES=("full","drop","strict","pool","zero","uniform","local")
CHECKS=(("local","strict"),("pool","strict"),("zero","pool"),("uniform","zero"),
        ("local","zero"),("local","uniform"))+tuple((m,"drop") for m in MODES[2:])
HEAD=Path("examples/detail/head.json")


def valid_cells(size):
    w,h=size
    side=max(size)
    def axis(n):
        left=(side-n)//2
        return [i for i in range(24) if i*side<24*(left+n) and (i+1)*side>24*left]
    return {24*y+x for x in axis(w) for y in axis(h)}


def check_row(row,valid):
    kept=set(row["kept"])
    k=row["k"]
    require(64<=k<=320 and len(kept)==k and sorted(kept)==row["kept"]
            and 0<=min(kept)<=max(kept)<576,"Selection")
    require(len(set(row["reserved"]))==len(row["reserved"])==min(k//4,len(valid))
            and set(row["reserved"])<=kept&valid,"Reserved tokens")
    require(row["available"]==len(valid-kept),"Non-padding source count")
    for name in ("strict","expanded"):
        links=row[name]
        require(len({a for a,b,s in links})==len(links),"Repeated assignment")
        if name=="expanded":
            require(len(row["cosine"])==len(links),"Cosine count")
        for i,(a,b,s) in enumerate(links):
            d=max(abs(a//24-b//24),abs(a%24-b%24))
            require(a in valid-kept and b in kept&valid,"Invalid source or destination")
            if name=="strict":
                require(d==1 and .599999<=s<=1.00001,"Invalid strict link")
            else:
                c=row["cosine"][i]
                require(1<=d<=2 and .349999<=c<=1 and
                        np.exp(-1)-1e-6<=s*d/c**2<=1+1e-6,"Invalid expanded link")
    modes=row["modes"]
    require(tuple(modes)==MODES,"Missing treatment")
    for key,v in modes.items():
        require(type(v["correct"])==bool and 1<=len(v["ids"])<=6 and
                type(v["exact"])==bool and 0<=v["full_choice_p"]<=v["top_p"]<=1,"Score fields")
        expected=v["mixture"]-.5*(v["entropy"]+modes["full"]["entropy"])
        require(abs(v["js"]-expected)<1e-11 and 0<=v["js"]<=np.log(2)+1e-12
                and 0<=v["tv"]<=1+1e-12 and v["entropy"]>=0,"Distribution mismatch")
        if key=="full":
            require(v["js"]==v["tv"]==0 and v["exact"],"Full baseline")


def audit(design,pairs):
    n={"hold":64,"dev":24}[design["phase"]]
    inputs=design["inputs"]
    require(len(inputs)==len(pairs)==n and design["modes"]==list(MODES) and
            design["seed"]==20261227 and design["limit"]==6,"Incomplete or incompatible study")
    require(design["head"]==digest(HEAD) and design["config"]==read(HEAD)["config"],"Frozen head")
    for f,value in design["files"].items():
        require(digest(Path(__file__).with_name(f))==value,"Study code changed: "+f)
    old=read(Path("examples/gqa/design.json"))["sample"]+read(HEAD)["fit"]+read(
        Path("examples/detail/hold/design.json"))["inputs"]
    for key in ("image","sha256"):
        a,b={x[key] for x in old},{x[key] for x in inputs}
        require(len(a)==344 and len(b)==n and (not a&b if n==64 else b<=a),"Image leakage")
    require(len({q for x in inputs for q in x["qids"]})==2*n,"Repeated question")
    for p,src in zip(pairs,inputs,strict=True):
        require(p["image"]==src["image"] and len(p["rows"])==2 and
                [r["qid"] for r in p["rows"]]==src["qids"],"Pair order")
        for r in p["rows"]:
            check_row(r,valid_cells(p["size"]))


def verify_local(design,pairs,raw):
    from .benchmark import clean
    from .fusion_study import image_for,replay_dev,setup
    data,folder,ref,current,_=setup(design["phase"])
    require(design==current,"Local configuration changed")
    for i,(pair,src) in enumerate(zip(pairs,data,strict=True)):
        require(list(image_for(src,folder).size)==pair["size"],"Local image")
        scores=np.load(raw/(pair["image"]+".npy"),allow_pickle=False)
        require(scores.shape==(2,len(MODES),32064) and scores.dtype=="<f4"
                and hashlib.sha256(scores.tobytes()).hexdigest()==pair["digest"],"Score checksum")
        for j,(r,q) in enumerate(zip(pair["rows"],src["items"],strict=True)):
            if ref is not None:
                replay_dev(ref[i]["rows"][j],r)
            for t,m in enumerate(MODES):
                v=r["modes"][m]
                metrics=measure(scores[j,0],scores[j,t])
                require(int(scores[j,t].argmax())==v["ids"][0] and
                        v["correct"]==(clean(v["prediction"])==clean(q["answer"])) and
                        all(v[k]==x for k,x in metrics.items()),"Local rescore")


def compare(rows,a,b,samples):
    left=[r["modes"][a] for r in rows]
    right=[r["modes"][b] for r in rows]
    def interval(diff):
        by_image=np.mean(np.asarray(diff).reshape(-1,2),axis=1)
        lo,hi=np.percentile(by_image[samples].mean(axis=1),[2.5,97.5])
        return dict(mean=float(by_image.mean()),low=float(lo),high=float(hi))
    d=[x["correct"]-y["correct"] for x,y in zip(left,right)]
    delta=[x["js"]-y["js"] for x,y in zip(left,right)]
    return dict(js=interval(delta),pp=interval(np.array(d)*100),gain=d.count(1),loss=d.count(-1),
                closer=sum(x<0 for x in delta),farther=sum(x>0 for x in delta),
                changed=sum(x["ids"]!=y["ids"] for x,y in zip(left,right)),
                changed_text=sum(x["prediction"]!=y["prediction"] for x,y in zip(left,right)))


def summarize(pairs):
    rows=[r for p in pairs for r in p["rows"]]
    samples=np.random.default_rng(20261227).integers(0,len(pairs),(10000,len(pairs)))
    methods={}
    for m in MODES:
        values=[r["modes"][m] for r in rows]
        js=[v["js"] for v in values]
        methods[m]=dict(correct=sum(v["correct"] for v in values),
            both=sum(all(r["modes"][m]["correct"] for r in p["rows"]) for p in pairs),
            mean_js=float(np.mean(js)),median_js=float(np.median(js)),
            tv=float(np.mean([v["tv"] for v in values])),
            first=sum(r["modes"][m]["ids"][0]==r["modes"]["full"]["ids"][0] for r in rows),
            same=sum(r["modes"][m]["ids"]==r["modes"]["full"]["ids"] for r in rows),
            exact=sum(v["exact"] for v in values))
    links={name:dict(sources=sum(len(r[name]) for r in rows),
                     receivers=sum(len({d for s,d,w in r[name]}) for r in rows),
                     active=sum(bool(r[name]) for r in rows)) for name in ("strict","expanded")}
    return dict(images=len(pairs),questions=len(rows),kept=sum(r["k"] for r in rows),
                removed=sum(576-r["k"] for r in rows),available=sum(r["available"] for r in rows),
                links=links,methods=methods,
                contrasts={a+"-"+b:compare(rows,a,b,samples) for a,b in CHECKS})


def pack(folder,design,pairs,result):
    folder.mkdir(parents=True,exist_ok=True)
    for name,value in (("design",design),("summary",result)):
        (folder/(name+".json")).write_text(json.dumps(value,indent=2)+"\n",encoding="utf8")
    (folder/"records.json.gz").write_bytes(gzip.compress(
        json.dumps(pairs,separators=(",",":")).encode(),mtime=0))
    with (folder/"scores.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["image","qid","method","kept","sources","correct","first_id",
                         "js_nat","tv","entropy","mixture_entropy","full_choice_probability"])
        for p in pairs:
            for r in p["rows"]:
                for m,v in r["modes"].items():
                    count=0 if m in ("full","drop") else len(r["strict" if m=="strict" else "expanded"])
                    writer.writerow([p["image"],r["qid"],m,576 if m=="full" else r["k"],count,
                                     int(v["correct"]),v["ids"][0],v["js"],v["tv"],v["entropy"],
                                     v["mixture"],v["full_choice_p"]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("dev","hold"))
    p.add_argument("--local",action="store_true")
    p.add_argument("--pack",action="store_true")
    args=p.parse_args()
    target=Path("examples/fusion")/args.phase
    src=Path("runs/fusion")/args.phase if args.local else target
    design=read(src/"design.json")
    pairs=load(src)
    require(design["phase"]==args.phase,"Split mismatch")
    audit(design,pairs)
    if args.local:
        verify_local(design,pairs,src/"logits")
    summary=summarize(pairs)
    if args.pack:
        require(args.local,"Only locally verified results can be packaged")
        pack(target,design,pairs,summary)
    if not args.local or args.pack:
        require(read(target/"summary.json")==summary and load(target)==pairs,"Archive mismatch")
    print(json.dumps(summary,indent=2))
