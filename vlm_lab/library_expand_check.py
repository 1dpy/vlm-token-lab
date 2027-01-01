"""CPU-only audit of second-batch coverage, paired target ranks and component timings."""
import argparse
import json
from pathlib import Path

import numpy as np

from .library_expand_data import MANIFEST, PUBLIC
from .library_expand_eval import METHODS, extend


def paired(a,b):
    delta=np.array(b,dtype=int)-np.array(a,dtype=int)
    rng=np.random.default_rng(537408)
    sim=sum(rng.choice(g,(10000,12)).sum(1) for g in delta.reshape(8,12))
    return dict(gain=int((delta>0).sum()),loss=int((delta<0).sum()),
                delta_pp=round(100*float(delta.mean()),3),
                ci95_pp=np.percentile(sim*100/96,[2.5,97.5]).round(3).tolist())


def time_stats(values):
    return dict(mean=round(float(np.mean(values)),3),
                p50=round(float(np.median(values)),3),
                p90=round(float(np.percentile(values,90)),3))


def verify(data):
    cases=json.loads(MANIFEST.read_bytes())["cases"]
    assert len(cases)==len({c["q"] for c in cases})==120
    assert len({q["target"] for q in cases[:96]})==96
    assert [r["i"] for r in data]==list(range(120))
    for r,c in zip(data,cases):
        assert bool(c["target"])==(r["i"]<96)
        assert 0<=r["initial"]<=r["size"]<=8
        if not c["target"]:
            assert r["initial"]==0
        batches=r["batches"]
        assert r["reason"] in ("","few","lead","short")
        assert (r["size"]<2)==(r["reason"]=="few")
        expected=[] if r["reason"] else [min(r["size"],4)]+([r["size"]-4] if r["size"]>4 else [])
        assert [len(b["scores"]) for b in batches]==expected
        assert all(b["ms"]>0 and 0<b["peak"]<=b["reserved"] and
                   np.isfinite(b["scores"]).all() for b in batches)
        assert r["expanded"]==extend(batches[0]["scores"] if batches else [],r["size"])
        assert r["adaptive"]==r["eight" if r["expanded"] else "four"]
        if len(batches)<2:
            assert r["four"]==r["eight"]
        for m in METHODS:
            n=r[m]["reviewed"]
            assert n==sum(expected[:1 if m=="four" or (m=="adaptive" and not r["expanded"]) else 2])
            if 0<r["initial"]<=n:
                assert 0<r[m]["rank"]<=n
            else:
                assert r[m]["rank"]==r["initial"]
            if not n:
                assert not r[m]["supported"]


def hits(data,m,k):
    return [0<r[m]["rank"]<=k for r in data]


def performance(data,m):
    path=[r["batches"][:(r[m]["reviewed"]+3)//4] for r in data]
    totals=[r["search_ms"]+sum(b["ms"] for b in batches) for r,batches in zip(data,path)]
    extras=[sum(b["ms"] for b in batches[1:]) for batches in path]
    return dict(second=sum(t>0 for t in extras),photos=sum(r[m]["reviewed"] for r in data),
                ms=time_stats(totals),extra_ms=time_stats(extras),
                peak_mib=max(max([r["search_peak"]]+[b["peak"] for b in batches])
                             for r,batches in zip(data,path)))


def report(data):
    verify(data)
    pos,neg=data[:96],data[96:]
    tail=[r for r in pos if len(r["batches"])>1]
    stats=dict(n=len(pos),absent=len(neg),eligible_second=len(tail),
               retained=sum(r["initial"]>0 for r in pos),
               outside_four=sum(r["initial"]>4 for r in pos),
               triggered_tail_targets=sum(r["initial"]>4 and r["expanded"] for r in pos))
    for m in METHODS:
        stats[m]=dict(positive=performance(pos,m),negative=performance(neg,m),
                      nonempty=sum(r["size"]>0 for r in neg),
                      supported=sum(r[m]["supported"] for r in neg))
        for k in (1,3):
            base,other=hits(pos,"four",k),hits(pos,m,k)
            stats[m][f"top{k}"]=dict(hits=sum(other),subset=sum(hits(tail,m,k)),**paired(base,other))
    a,b=stats["adaptive"],stats["four"]
    extra=a["positive"]["extra_ms"]
    stats["adopt"]=bool(a["top1"]["delta_pp"]>=3 and a["top1"]["ci95_pp"][0]>0
                        and a["top3"]["hits"]>=b["top3"]["hits"]
                        and a["nonempty"]<=b["nonempty"] and a["supported"]<=b["supported"]
                        and extra["mean"]<=100 and extra["p90"]<=500)
    return stats


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file",type=Path,nargs="?",default=PUBLIC/"expand-results.jsonl")
    rows=[json.loads(s) for s in parser.parse_args().file.read_bytes().splitlines()]
    print(json.dumps(report(rows),indent=2))
