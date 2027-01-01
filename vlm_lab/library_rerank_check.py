"""Recompute photo reranking metrics from anonymous ranks and synchronized timings."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from .library_rerank_data import PUBLIC


def times(values):
    if not values:
        return None
    return dict(zip(("p50","p90"),np.percentile(values,[50,90]).round(3).tolist()))


def interval(diff):
    # Rows are in frozen order. Resample paired outcomes within each gallery.
    rng=np.random.default_rng(3765)
    a,b=np.asarray(diff,dtype=float).reshape(2,64)
    samples=(rng.choice(a,(10000,64)).mean(1)+rng.choice(b,(10000,64)).mean(1))*50
    return np.percentile(samples,[2.5,97.5]).round(3).tolist()


def hits(rank):
    return {f"top{k}":int(((rank>=1)&(rank<=k)).sum()) for k in (1,3,5,8)}


def accuracy(base,rank):
    delta=(rank==1).astype(int)-(base==1).astype(int)
    ans=dict(**hits(rank),gain=int((delta>0).sum()),loss=int((delta<0).sum()),
             pp=round(float(delta.mean()*100),3))
    if len(delta)==128:
        ans["ci95_pp"]=interval(delta)
    return ans


def replay_development():
    """Replay only the three development weights without accessing any photos."""
    dev=[json.loads(line) for line in (PUBLIC/"rerank-dev.jsonl").read_bytes().splitlines()]
    assert [r["idx"] for r in dev]==list(range(36))
    base=np.array([r["before"] for r in dev])
    out=dict(n=len(dev),base=int((base==1).sum()),light=sum(r["light"]==1 for r in dev))
    for weight in (.018,.040,.080):
        ranks=[]
        for row in dev:
            d=row["scores"]
            rank=row["before"]
            if 0<rank<=len(d):
                score=[s+weight*math.tanh(v/4) for s,v in zip(row["sims"],d)]
                order=sorted(range(len(d)),key=lambda i:-score[i])
                rank=order.index(rank-1)+1
            ranks.append(rank)
        item=accuracy(base,np.array(ranks))
        out[f"{weight:.3f}"]={k:item[k] for k in ("top1","gain","loss")}
    return out


def check(records,queries):
    assert [(r["group"],r["i"]) for r in records]==[(g,i) for g in "AB" for i in range(64)]
    cases=[q for g in "AB" for q in queries["cases"][g]]
    assert len(cases)==len({c["name"] for c in cases})==len({c["query"] for c in cases})==128
    assert [c["name"] for c in cases]==[n for x in queries["collections"].values() for n in x["targets"]]
    base=np.array([r["base"] for r in records])
    assert all(0<=r["base"]<=r["size"]<=8 and r["base_ms"]>=0 for r in records)
    report=dict(n=len(records),base=hits(base),base_ms=times([r["base_ms"] for r in records]),
                galleries={g:dict(base=hits(base[s])) for g,s in (("A",slice(64)),("B",slice(64,None)))})
    for method in ("light","qwen"):
        rows=[r[method] for r in records]
        for row,r in zip(rows,records):
            k=row["n"]
            assert k==(min(4,r["size"]) if not row["reason"] else 0)
            assert (row["reason"]=="few")==(r["size"]<2)
            assert row["ms"]>=0 and 0<=row["peak"]<=row["reserved"]
            if k:
                assert k>=2 and row["cache_ms"]>=0
            if 0<r["base"]<=k:
                assert 0<row["rank"]<=k
            else:
                assert row["rank"]==r["base"]
        rank=np.array([r["rank"] for r in rows])
        for group,s in (("A",slice(64)),("B",slice(64,None))):
            report["galleries"][group][method]=accuracy(base[s],rank[s])
        applied=[r for r in rows if r["n"]]
        warm=[r["ms"] for r in applied if not r["cold"]]
        skipped=Counter(r["reason"] for r in rows if not r["n"])
        report[method]=dict(**accuracy(base,rank),applied=len(applied),skipped=dict(skipped),
            warm_n=len(warm),warm_extra_ms=times(warm),
            cold_extra_ms=[r["ms"] for r in applied if r["cold"]],
            repeat_extra_ms=times([r["cache_ms"] for r in applied]),
            peak_allocated_mib=max(r["peak"] for r in applied),
            peak_reserved_mib=max(r["reserved"] for r in applied),
            failures_outside_four=int((((base>4)|(base==0))&(rank!=1)).sum()))
    report["before_first_qwen_mib"]=next((r["before_allocated"] for r in records
                                        if r["qwen"]["n"] and r["qwen"]["cold"]),None)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records",nargs="?",type=Path,default=PUBLIC/"rerank-results.jsonl")
    args=parser.parse_args()
    records=[json.loads(line) for line in args.records.read_bytes().splitlines()]
    queries=json.loads((PUBLIC/"rerank-queries.json").read_bytes())
    report=check(records,queries)
    report["development"]=replay_development()
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
