"""CPU-only paired metrics for recall-by-description on the frozen gallery."""
import argparse
import json
from pathlib import Path

import numpy as np

from .library import query_text
from .library_expand_check import time_stats
from .library_match import decide
from .library_memory import describe
from .library_memory_data import MANIFEST,PUBLIC,TOPICS
from .library_memory_eval import GROUPS
from .library_rerank import eligible

BASIC=("original","memory")
DETAIL=("original_detail","memory_detail")


def audit(rows):
    frozen=json.loads(MANIFEST.read_bytes())
    cases=frozen["cases"]
    assert len(cases)==len(rows)==len({query_text(c["q"]) for c in cases})==144
    assert len({c["target"] for c in cases if c["target"]})==96
    assert [r["i"] for r in rows]==list(range(144))
    for i,(row,c) in enumerate(zip(rows,cases)):
        assert c["topic"]==TOPICS[i//18] and c["group"]==GROUPS[i%18]
        assert bool(c["target"])==(i%18<12)
        assert bool(c["detail"])==(c["group"]=="vague")
        methods=BASIC+DETAIL if c["detail"] else BASIC
        assert set(row)=={"i",*methods}
        for k in methods:
            x=row[k]
            n=x["size"]
            assert x["ms"]>=0 and x["extra_ms"]>=0 and x["peak"]>0
            assert 0<=x["initial"]<=n==len(x["sims"])<=8 and len(x["scores"])==min(n,4)
            if not c["target"]:
                assert x["initial"]==0
            if not n:
                assert x["rank"]==0 and not x["weak"]
                continue
            detail=c["detail"] if k in DETAIL else ""
            raw=query_text(c["q"]+("，"+detail if detail else ""))
            hints=describe(c["q"],detail)
            q=hints.main if k.startswith("memory") else raw
            assert x["sims"]==sorted(x["sims"],reverse=True)
            items=[dict(kind="album",id=j+1,similarity=s) for j,s in enumerate(x["sims"])]
            order,weak=decide(items,x["scores"])
            if eligible(items,q):
                order=items
            assert weak==x["weak"]
            assert next((j for j,r in enumerate(order,1) if r["id"]==x["initial"]),0)==x["rank"]
    return cases


def value(x,check):
    if check and x["weak"]:
        return 0
    return x["rank"] if check else x["initial"]


def visible(x,check):
    return x["size"]>0 and not (check and x["weak"])


def latency(x,check):
    return x["ms"]+(x["extra_ms"] if check else 0)


def diff(a,b):
    delta=np.array(b,dtype=int)-np.array(a,dtype=int)
    rng=np.random.default_rng(415316)
    # Each of eight topics has equal weight and equal query count.
    groups=delta.reshape(8,-1)
    sampled=sum(rng.choice(g,(10000,len(g))).sum(1) for g in groups)
    return dict(gain=int((delta>0).sum()),loss=int((delta<0).sum()),
                pp=round(float(delta.mean()*100),3),
                ci95=np.percentile(sampled*100/len(delta),[2.5,97.5]).round(3).tolist())


def compare(rows,check,methods=BASIC):
    out={}
    hits=[]
    for key in methods:
        ranks=[value(row[key],check) for row in rows]
        hits.append([v==1 for v in ranks])
        out[key]=dict(top1=ranks.count(1),top3=sum(0<r<=3 for r in ranks),
                      kept=sum(r>0 for r in ranks))
    return dict(**out,change=diff(*hits))


def summary_for(rows,cases,check):
    pos=[r for r,c in zip(rows,cases) if c["target"]]
    neg=[r for r,c in zip(rows,cases) if not c["target"]]
    report=compare(pos,check)
    fp=[]
    for key in BASIC:
        flags=[visible(r[key],check) for r in neg]
        fp.append(flags)
        report[key].update(fp=sum(flags),fp_near=sum(y for r,y in zip(neg,flags)
                                   if cases[r["i"]]["group"]=="near"),
                           ms=time_stats([latency(r[key],check) for r in rows]),
                           peak=max(r[key]["peak"] for r in rows))
    report["fp_change"]=diff(*fp)
    for g in ("spoken","vague","mistaken","precise"):
        sub=[r for r,c in zip(rows,cases) if c["group"]==g]
        report[g]=compare(sub,check)
        if g=="vague":
            report["detail"]=compare(sub,check,DETAIL)
            report["extra_clue"]=compare(sub,check,("memory","memory_detail"))
        if g=="mistaken":
            report["explicit"]=compare([r for r in sub if r["i"]%18!=8],check)
            report["unmarked"]=compare([r for r in sub if r["i"]%18==8],check)
    a,b=report["original"],report["memory"]
    report["meets_counts"]=bool(b["top1"]-a["top1"]>=4 and b["kept"]>=a["kept"]-2
                               and b["fp"]<=a["fp"]+2)
    report["p90_difference_ms"]=round(b["ms"]["p90"]-a["ms"]["p90"],3)
    return report


def report(rows):
    cases=audit(rows)
    out={k:summary_for(rows,cases,k=="checked") for k in ("fast","checked")}
    out["same_input"]=sum(describe(c["q"]).main==query_text(c["q"]) and
                          not describe(c["q"]).optional for c in cases)
    out["soft_input"]=sum(bool(describe(c["q"]).optional) for c in cases)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path,nargs="?",default=PUBLIC/"memory-results.jsonl")
    print(json.dumps(report([json.loads(line) for line in p.parse_args().results.read_bytes().splitlines()]),indent=2))
