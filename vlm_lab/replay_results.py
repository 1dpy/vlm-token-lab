"""Audit experiment 13 outputs and estimate paired, source-level latency ratios."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .temporal_data import ROOT as PREV,PHASES,fingerprint
from .temporal_results import audit as archive12,check,load

ROOT=Path("examples/replay")
SPEED=("orig_full","fast_full","orig_project","vision_project","fast_project")
CHECKS=set("pixels visual mixed lengths budget map0 map1 map2 map3 times kept links swaps scales full_logits full_pred project_logits project_pred".split())
PAIRS=(("fast_project","orig_project"),("fast_project","fast_full"),("fast_full","orig_full"),
       ("vision_project","orig_project"),("fast_project","vision_project"),("fast_project","orig_full"))
SEED=20261231


def fallback(lengths):
    q,ctrl,short=lengths
    probes=[["probe",n] for n in (q,ctrl,q,ctrl) if not 640<=n<=768]
    return probes+[["answer",n] for n in (q,short) if not (321<=n<=448 or 640<=n<=768)]


def audit(meta,data,times,local=False):
    phase=meta["phase"]
    previous,records,timing=load(PREV/phase)
    archive12(previous,records,timing,local)
    check(meta==dict(previous,speed=list(SPEED),replay_seed=SEED,replay=meta["replay"]),"Experiment 12 metadata")
    check(set(meta["replay"])=={"replay_kernels.py","replay_runner.py","replay_study.py","temporal_results.py"},
          "Missing code fingerprint")
    for f,digest in meta["replay"].items():
        check(fingerprint(Path(__file__).with_name(f))==digest,"Replay code changed "+f)
    scan=json.loads((ROOT/"shapes.json").read_bytes())
    for group,(lo,hi) in dict(short=(321,448),long=(640,768),probe=(640,768)).items():
        a,b=scan["shapes"][group]
        check(a==b and all(a[str(i)]==next(v for v in (340,384,448,768) if i<=v)
                           for i in range(lo,hi+1)),"Prefix mismatch")
    check(len(data)==len(records),"Missing source")
    observed=[]
    for p,old in zip(data,records,strict=True):
        check(p["source"]==old["source"] and len(p["rows"])==len(old["rows"]),"Source order")
        check(1<=p["graphs"]<=6 and 0<p["base"]<=p["resident"] and p["build"]>0,"Capture metadata")
        for row,ref in zip(p["rows"],old["rows"],strict=True):
            observed.append(row["lengths"])
            flags=row["checks"]
            check(set(flags)==CHECKS and all(t is True for t in flags.values()),"Mismatch "+p["source"])
            check(row["fallback"]==fallback(row["lengths"]),"Missing or spurious fallback")
            q,ctrl,short=row["lengths"]
            check(q-512+row["k"]==short and row["k"]==len(ref["kept"]),"Length changed")
            for m in ("full","project"):
                check(all(row[m][k]==ref["modes"][m][k] for k in ("pred","logits")),"Output changed")
    check(observed==scan["lengths"][phase],"Length log")
    check(len(times)==(300 if phase=="fresh" else 0),"Incomplete timing")
    for idx,t in enumerate(times):
        i=idx//25
        trial=idx%25//5
        m=SPEED[(i+trial+idx%5)%5]
        target=m.split("_")[-1]
        p=data[i]
        row=p["rows"][0]
        check(t["source"]==p["source"] and t["trial"]==trial and t["method"]==m and
              t["mode"]==target and t["build"]==0 and t["graphs"]>=1,"Timing rotation")
        check(t["k"]==(512 if target=="full" else row["k"]) and
              all(t[k]==row[target][k] for k in ("pred","logits")),"Timed prediction")
        expected=row["fallback"] if m=="fast_project" else []
        check(t["fallback"]==expected,"Timing fallback")
        check(all(np.isfinite(t[k]) and t[k]>0 for k in ("ms","prepare","mix","answer","mib","resident"))
              and abs(t["ms"]-t["prepare"]-t["mix"]-t["answer"])<1e-5 and
              t["mib"]>=t["resident"],"Timing values")


def paired(times,new,old):
    lookup={(t["method"],t["source"],t["trial"]):t["ms"] for t in times}
    names=list(dict.fromkeys(t["source"] for t in times))
    ratios=np.array([np.median([lookup[new,s,j]/lookup[old,s,j] for j in range(5)]) for s in names])
    draws=np.random.default_rng(SEED).choice(ratios,size=(10000,len(names)),replace=True)
    interval=np.percentile(np.median(draws,axis=1),[2.5,97.5])
    return dict(new=new,old=old,ratio=float(np.median(ratios)),ci=interval.tolist(),
                faster=int(np.sum(ratios<1)),by_source=dict(zip(names,ratios.tolist(),strict=True)))


def timing_stats(times):
    speed={}
    for m in SPEED:
        part=[t for t in times if t["method"]==m]
        x={k:float(np.median([t[k] for t in part])) for k in ("k","ms","prepare","mix","answer","resident")}
        x.update(p95=float(np.percentile([t["ms"] for t in part],95)),peak=max(t["mib"] for t in part),
                 extra=max(t["mib"]-t["resident"] for t in part),count=len(part))
        speed[m]=x
    return speed


def paired_cost(times):
    """Descriptive diagnosis only. Match each projected call with the same trial of optimized full."""
    full={(t["source"],t["trial"]):t for t in times if t["method"]=="fast_full"}
    deltas=[]
    for t in times:
        if t["method"]=="fast_project":
            base=full[t["source"],t["trial"]]
            deltas.append([t["prepare"]+t["mix"]-base["prepare"]-base["mix"],
                           base["answer"]-t["answer"],t["ms"]-base["ms"]])
    values=np.asarray(deltas)
    check(np.allclose(values[:,0]-values[:,1],values[:,2],rtol=0,atol=1e-5),"Stage balance")
    return dict(preparation=float(np.median(values[:,0])),answer_saved=float(np.median(values[:,1])),
                extra=float(np.median(values[:,2])),faster_answer=int(sum(values[:,1]>0)),
                slower_total=int(sum(values[:,2]>0)),n=len(deltas))


def summarize(data,times):
    rows=[r for p in data for r in p["rows"]]
    return dict(sources=len(data),questions=len(rows),passed=sum(all(r["checks"].values()) for r in rows),
                fallback=[dict(source=p["source"],index=i,detail=r["fallback"]) for p in data
                          for i,r in enumerate(p["rows"]) if r["fallback"]],
                graphs=max(p["graphs"] for p in data),build=max(p["build"] for p in data),
                base=data[0]["base"],resident=max(p["resident"] for p in data),
                speed=timing_stats(times) if times else {},
                cost=paired_cost(times) if times else {},
                pairs=[paired(times,*pair) for pair in PAIRS] if times else [])


def pack(folder,meta,data,times,stats):
    folder.mkdir(parents=True,exist_ok=True)
    for name,obj in (("design",meta),("timing",times),("summary",stats)):
        if obj:
            (folder/(name+".json")).write_text(json.dumps(obj,indent=2)+"\n",encoding="utf8")
    (folder/"records.json.gz").write_bytes(gzip.compress(
        json.dumps(data,separators=(",",":")).encode(),mtime=0))
    if times:
        fields="source trial method k ms prepare mix answer resident mib pred".split()
        with (folder/"latency.csv").open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore",lineterminator="\n")
            w.writeheader()
            w.writerows(times)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=PHASES)
    parser.add_argument("--pack",action="store_true")
    parser.add_argument("--local",action="store_true")
    args=parser.parse_args()
    folder=ROOT/args.phase
    meta,data,times=load(Path("runs/replay")/args.phase if args.pack else folder)
    check(meta["phase"]==args.phase,"Wrong split")
    audit(meta,data,times,args.pack or args.local)
    stats=summarize(data,times)
    if args.pack:
        pack(folder,meta,data,times,stats)
    check((meta,data,times)==load(folder) and json.loads((folder/"summary.json").read_bytes())==stats,
          "Archive mismatch")
    print(args.phase,stats["passed"],"verified,",len(stats["fallback"]),"with fallback,",len(times),"timings")
    for p in stats["pairs"]:
        print(p["new"],p["old"],round(p["ratio"],4),np.round(p["ci"],4),p["faster"])
