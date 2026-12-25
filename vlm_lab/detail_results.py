"""Recompute matched question and area metrics. Uses only NumPy unless --local is set."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

MODES=("full","joint","content","guard","other","drop")
CHECKS=(("guard","content"),("guard","joint"),("guard","other"),("guard","drop"),
        ("content","joint"),("guard","full"))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def load(folder):
    packed=folder/"records.json.gz"
    if packed.exists():
        with gzip.open(packed,"rt",encoding="utf8") as f:
            return json.load(f)
    return read(folder/"records.json")


def require(condition,message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def audit(design,pairs,head_path):
    expected={"dev":24,"hold":64}[design["phase"]]
    require(len(pairs)==len(design["inputs"])==expected,"Incomplete archive")
    require(digest(head_path)==design["weights"],"Head checksum differs")
    require(design["modes"]==list(MODES) and design["small_threshold"]==.02,"Unexpected treatment")
    training=read(head_path)["fit"]
    prior=read(Path("examples/gqa/design.json"))["sample"]
    for key in ("image","sha256"):
        a,b,c=({p[key] for p in group} for group in (training,prior,design["inputs"]))
        require(len(a)==128 and len(b)==152 and len(c)==expected and not (a&b or a&c),"Split mismatch")
        require((not b&c) if design["phase"]=="hold" else c<=b,"Source leakage")
    for p,src in zip(pairs,design["inputs"],strict=True):
        require(p["image"]==src["image"] and len(p["rows"])==2 and
                [r["qid"] for r in p["rows"]]==src["qids"],"Incorrect pairing")
        for r in p["rows"]:
            k=r["k"]
            require(64<=k<=320 and list(r["modes"])==list(MODES) and type(r["small"])==bool,
                    "Unexpected budget, subset or method list")
            methods=r["modes"]
            for m,val in methods.items():
                require(type(val["correct"])==bool and val["ids"] and
                        0<=val["coverage"]<=1 and 0<=val["blank"]<=576,"Invalid scores")
                indices=val["kept"]
                if m=="full":
                    require(indices==[] and val["coverage"]==1 and not val["reserved"],"Full baseline")
                    continue
                keep=set(indices)
                require(len(keep)==k and sorted(keep)==indices and min(keep)>=0 and
                        max(keep)<576 and val["blank"]<=k,"Invalid kept set")
                reserved=val["reserved"]
                require(set(reserved)<=keep and len(set(reserved))==len(reserved)
                        and len(reserved)<=(k//4 if m in ("guard","other","drop") else 0),"Bad reserve")
                require(len({a for a,b,s in val["links"]})==len(val["links"]),"Duplicate source")
                for a,b,s in val["links"]:
                    require(0<=a<576 and a not in keep and b in keep and .599999<=s<=1.00001 and
                            max(abs(a//24-b//24),abs(a%24-b%24))==1,"Bad merge")
                for a,b,c in val["swaps"]:
                    require(a in keep and b in keep and c not in keep and 0<=c<576,"Bad pair decision")
            for key in ("kept","swaps","reserved","blank","coverage"):
                require(methods["guard"][key]==methods["drop"][key],"Fusion must preserve selection")
            require(not methods["drop"]["links"],"Fusion not disabled")
            require(len(methods["guard"]["reserved"])==min(k//4,k-methods["content"]["blank"]),
                    "Wrong reservation size")
            require(methods["guard"]["blank"]==methods["other"]["blank"]==methods["content"]["blank"]
                    <=methods["joint"]["blank"],"Padding unexpectedly increased")
            require(len(set(methods["guard"]["kept"])-set(methods["content"]["kept"]))<=k//4,
                    "Exceeded protection budget")
        left,right=p["rows"]
        for x,y in ((left,right),(right,left)):
            a=x["modes"]["guard"]["reserved"]
            b=y["modes"]["other"]["reserved"]
            n=min(len(a),len(b))
            require(a[:n]==b[:n],"Wrong question used for localization")


def pct(value):
    return round(100*float(value),4)


def summarize(pairs):
    rows=[r for p in pairs for r in p["rows"]]
    small=np.array([r["small"] for r in rows])
    masks={"all":np.ones(len(rows),dtype=bool),"small":small,"larger":~small}
    n=len(pairs)
    rng=np.random.default_rng(20261226)
    # Each draw samples images and therefore keeps both questions together.
    take=rng.integers(0,n,(10000,n))
    summary=dict(images=n,questions=len(rows),mean_k=round(float(np.mean([r["k"] for r in rows])),4),
                 methods={},contrasts={})
    hits,area={},{}
    for m in MODES:
        items=[r["modes"][m] for r in rows]
        h=hits[m]=np.array([v["correct"] for v in items],dtype=int)
        c=area[m]=np.array([v["coverage"] for v in items])
        result=dict(both=int(h.reshape(-1,2).prod(1).sum()),blank=sum(v["blank"] for v in items),
                    fused=sum(len(v["links"]) for v in items))
        for key,mask in masks.items():
            if mask.any():
                result[key]=dict(n=int(mask.sum()),correct=int(h[mask].sum()),
                                 accuracy=pct(h[mask].mean()),coverage=pct(c[mask].mean()),
                                 missed=int((c[mask]==0).sum()))
        summary["methods"][m]=result

    def estimate(d,mask):
        num=(d*mask).reshape(-1,2).sum(1)[take].sum(1)
        den=mask.reshape(-1,2).sum(1)[take].sum(1)
        valid=den>0
        lo,hi=np.quantile(num[valid]/den[valid],[.025,.975])
        return dict(pp=pct(d[mask].mean()),ci=[pct(lo),pct(hi)])

    for a,b in CHECKS:
        delta=hits[a]-hits[b]
        result={}
        for key,mask in masks.items():
            if mask.any():
                result[key]=dict(gain=int((delta[mask]>0).sum()),loss=int((delta[mask]<0).sum()),
                                 accuracy=estimate(delta,mask),coverage=estimate(area[a]-area[b],mask))
        summary["contrasts"][a+"-"+b]=result
    summary["replaced_vs_content"]=sum(len(set(r["modes"]["guard"]["kept"])-
                                              set(r["modes"]["content"]["kept"])) for r in rows)
    return summary


def local_verify(design,pairs,head_path):
    from .detail_study import setup,grade,image_for
    inputs,folder,_,_,ref=setup(design["phase"],head_path)
    for key in ("methods","inputs","config","weights"):
        require(ref[key]==design[key],"Local code or data differs: "+key)
    for pair,p in zip(pairs,inputs,strict=True):
        im=image_for(p,folder)
        rows=json.loads(json.dumps(pair["rows"]))
        require(grade(rows,p,im.size)==pair,"Label or geometric audit failed")


def export(src,out,head_path,local=False,pack=False):
    design=read(src/"design.json")
    pairs=load(src)
    audit(design,pairs,head_path)
    if local:
        local_verify(design,pairs,head_path)
    summary=summarize(pairs)
    out.mkdir(exist_ok=True,parents=True)
    if pack:
        data=json.dumps(pairs,ensure_ascii=False,separators=(",",":")).encode("utf8")
        (out/"records.json.gz").write_bytes(gzip.compress(data,compresslevel=9,mtime=0))
        (out/"design.json").write_text(json.dumps(design,indent=2)+"\n",encoding="utf8")
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    with (out/"scores.csv").open("w",encoding="utf8",newline="") as f:
        wr=csv.writer(f,lineterminator="\n")
        wr.writerow(["image","qid","small","method","count","correct","coverage","blank","reserved","merged"])
        for p in pairs:
            for r in p["rows"]:
                for mode,v in r["modes"].items():
                    wr.writerow([p["image"],r["qid"],int(r["small"]),mode,len(v["kept"]) or 576,
                                 int(v["correct"]),v["coverage"],v["blank"],len(v["reserved"]),len(v["links"])])
    print("Verified",summary["images"],"images")
    for name,v in summary["methods"].items():
        print(name,v["all"]["correct"],v["small"]["coverage"],v["small"]["missed"])
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--head",type=Path,default=Path("examples/detail/head.json"))
    parser.add_argument("--local",action="store_true")
    parser.add_argument("--pack",action="store_true")
    args=parser.parse_args()
    export(args.src,args.out,args.head,args.local,args.pack)
