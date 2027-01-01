"""Reconstruct every rank and abstention from the public numeric record, CPU only."""
import argparse
import json
from pathlib import Path

import numpy as np

from .library_abstain_data import MANIFEST, PUBLIC
from .library_expand_check import time_stats
from .library_match import decide
from .library_rerank import eligible
from .library_photos import PRESETS
from .library import query_text

METHODS=("quick","strict","four","first_only","unanimous")


def audit(rows):
    cases=json.loads(MANIFEST.read_bytes())["cases"]
    assert len(cases)==len(rows)==len({query_text(c["q"]) for c in cases})==128
    assert [r["i"] for r in rows]==list(range(128))
    assert [c["group"] for c in cases]==["positive"]*64+["near"]*48+["absent"]*16
    for r,c in zip(rows,cases):
        n=r["size"]
        assert 0<=r["initial"]<=n==len(r["similarities"])<=8
        assert 0<=r["strict_rank"]<=r["strict_size"]<=4
        assert len(r["scores"])==min(4,n)
        assert r["fast_ms"]>=0 and r["check_ms"]>=0
        if not c["target"]:
            assert r["initial"]==r["strict_rank"]==0
        if not n:
            assert r["rank"]==r["strict_size"]==0 and not r["weak"]
            assert r["first"] is None
            continue
        assert r["repeat_ms"]>=0
        sims=r["similarities"]
        assert sorted(sims,reverse=True)==sims
        # Strict selection is a prefix of balanced, using unrounded similarities.
        floor,band,limit=PRESETS["strict"]
        assert r["strict_size"]<=min(n,limit)
        assert r["strict_rank"]==(r["initial"] if r["initial"]<=r["strict_size"] else 0)
        for i,s in enumerate(sims[:limit]):
            gap=s-max(floor,sims[0]-band)
            assert gap>=-.00011 if i<r["strict_size"] else gap<=.00011
        items=[dict(id=i,kind="album",similarity=s) for i,s in enumerate(sims)]
        skip=eligible(items,query_text(c["q"]))
        assert skip==r["old_skip"]
        order,weak=decide(items,r["scores"])
        if skip:
            order=items
        assert weak==r["weak"]==(max(r["scores"])<0)
        assert order[0]["id"]==r["first"]
        assert next((i+1 for i,x in enumerate(order) if x["id"]+1==r["initial"]),0)==r["rank"]


def decision(r,m):
    if m=="strict":
        return r["strict_size"],r["strict_rank"]
    if m=="quick":
        return r["size"],r["initial"]
    if m=="unanimous" and r["weak"]:
        return 0,0
    if m=="first_only" and r["size"] and r["scores"][r["first"]]<0:
        return 0,0
    return r["size"],r["rank"]


def interval(deltas,split=64):
    rng=np.random.default_rng(471538)
    groups=(deltas[:split],deltas[split:])
    samples=sum(rng.choice(g,(10000,len(g))).sum(1) for g in groups if len(g))
    return np.percentile(samples*100/len(deltas),[2.5,97.5]).round(3).tolist()


def report(rows):
    audit(rows)
    report=dict(peak_mib=max(r["peak"] for r in rows),
                checked=sum(r["size"]>0 for r in rows),
                repeat_ms=time_stats([r["repeat_ms"] for r in rows if r["size"]]))
    for m in METHODS:
        result=[decision(r,m) for r in rows]
        pos=[rank for _,rank in result[:64]]
        neg=[int(n>0) for n,_ in result[64:]]
        removed=[int(r["size"]>0)-v for r,v in zip(rows[64:],neg)]
        lost=[int(r["rank"]>0)-int(v>0) for r,v in zip(rows[:64],pos)]
        lost_first=[int(r["rank"]==1)-int(v==1) for r,v in zip(rows[:64],pos)]
        stats=dict(retained=sum(v>0 for v in pos),top1=pos.count(1),top3=sum(0<v<=3 for v in pos),
                   near=sum(neg[:48]),absent=sum(neg[48:]),fp=sum(neg),
                   fp_drop_ci=interval(removed,48),recall_loss_ci=interval(lost),
                   top1_loss_ci=interval(lost_first))
        if m!="strict":
            extra=[r["check_ms"] if r["size"] and (m in ("first_only","unanimous") or
                   (m=="four" and not r["old_skip"])) else 0. for r in rows]
            stats["extra_ms"]=time_stats(extra)
            stats["ms"]=time_stats([x+r["fast_ms"] for x,r in zip(extra,rows)])
        report[m]=stats
    # Case 64 is a real match. Preserve the original protocol and report
    # a separate label audit, without changing any scores or selecting a rule.
    corrected=rows[65:]
    sensitivity=[r for r in corrected if r["i"] not in (68,77,102)]
    def count(items,m):
        return sum(decision(r,m)[0]>0 for r in items)
    report["label_audit"]=dict(n=len(corrected),
        fp={m:count(corrected,m) for m in METHODS},
        drop_ci=interval([int(r["size"]>0)-int(decision(r,"unanimous")[0]>0) for r in corrected],47),
        sensitivity_n=len(sensitivity),sensitivity_fp={m:count(sensitivity,m) for m in METHODS})
    report["triggered_ms"]=time_stats([r["check_ms"] for r in rows if r["size"]])
    a,b=report["unanimous"],report["four"]
    report["collapse_on_request"]=bool((b["fp"]-a["fp"])*100>=20*64 and a["fp_drop_ci"][0]>0
        and (b["retained"]-a["retained"])*100<=5*64 and (b["top1"]-a["top1"])*100<=5*64
        and a["extra_ms"]["p90"]<=1000)
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file",type=Path,nargs="?",default=PUBLIC/"abstain-results.jsonl")
    print(json.dumps(report([json.loads(x) for x in ap.parse_args().file.read_bytes().splitlines()]),indent=2))
