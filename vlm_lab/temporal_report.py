"""Local-only interactive replay of precomputed predictions and cross-frame updates."""
import argparse
from pathlib import Path
import json

from .temporal_data import ROOT,PHASES,sources
from .temporal_results import audit,check,flatten,load,summarize
from .temporal_precision import summary as readout_summary
from .video_report import pictures


def cache_frames(cache,phases):
    for phase in phases:
        for i,p in enumerate(sources(phase)):
            for j,q in enumerate(p["items"]):
                if phase!="fresh" or not j:
                    pictures(p,j,cache)
            if (i+1)%10==0:
                print("frames",phase,i+1,flush=True)


def collect(phase,cache):
    meta,pairs,times=load(ROOT/phase)
    check(meta["phase"]==phase,"Split mismatch")
    audit(meta,pairs,times,local=True)
    stats=summarize(meta,pairs,times)
    check(stats==json.loads((ROOT/phase/"summary.json").read_bytes()),"Stale results")
    flat=iter(flatten(meta,pairs))
    media={}
    rows=[]
    for p,src in zip(pairs,sources(phase),strict=True):
        for j,(r,q) in enumerate(zip(p["rows"],src["items"],strict=True)):
            name=q["video"]
            if name not in media:
                media[name]=pictures(p,0 if phase=="fresh" else j,cache)
            check(r["times"]==media[name]["times"],"Frame alignment")
            info=next(flat)
            cross=[[a,b,w] for a,b,w in r["links"] if a//64!=b//64]
            rows.append(dict(source=p["source"],video=name,dim=q["dim"],question=q["question"],
                 label=q["label"],choices=q["choices"],kept=r["kept"],modes=info["modes"],
                 links=[[a,b,w,g] for (a,b,w),g in zip(cross,r["scales"],strict=True)]))
    if phase=="fresh":
        sensitivity=json.loads((ROOT/phase/"readout.json").read_bytes())
        stats["precision"]=readout_summary(meta,pairs,sensitivity["rows"])
        check(stats["precision"]==sensitivity["summary"],"Precision mismatch")
        for row,record in zip(rows,sensitivity["rows"],strict=True):
            row["precise"]={m:record[m] for m in ("dual","project")}
    return dict(rows=rows,media=media,stats=stats)


def build(out,cache,dev_only=False):
    phases=("dev",) if dev_only else ("fresh","revisit","dev")
    payload={phase:collect(phase,cache) for phase in phases}
    template=Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    check(template.count("/*DATA*/null")==1,"Report template")
    out.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(payload,separators=(",",":")).replace("<","\\u003c")
    out.write_text(template.replace("/*DATA*/null",raw),encoding="utf8")
    print(out,out.stat().st_size)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("runs/12 视频跨帧融合与时间变化实验.html"))
    p.add_argument("--cache",type=Path,default=Path("runs/filmstrip-v1"))
    p.add_argument("--cache-only",action="store_true")
    p.add_argument("--dev-only",action="store_true")
    a=p.parse_args()
    if a.cache_only:
        cache_frames(a.cache,PHASES)
    else:
        build(a.out,a.cache,a.dev_only)
