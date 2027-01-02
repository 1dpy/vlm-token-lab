"""CPU-only paired scoring. Queries without a question stay in every denominator."""
import argparse
import json
from pathlib import Path
import re
import numpy as np

from . import library_ask as ask, library_soft as soft
from .library_ask_check import ci
from .library_ask_data import PUBLIC
from .library_expand_check import time_stats
from .library_match import decide
from .library_memory import describe
from .library_rerank import eligible as no_reorder
from .library_soft_eval import manifest

TIERS = ("sure","likely","low")


def base(row,c,checked):
    items = [dict(kind="album",id=i,similarity=s) for i,s in zip(row["ids"],row["sims"])]
    clue = describe(c["q"])
    if checked:
        if items:
            ordered,weak = decide(items,row["scores"])
            assert weak == row["weak"]
            if not no_reorder(items,clue.main):
                items = ordered
            if weak:
                items = []
        else:
            assert not row["weak"]
    q = row["checked" if checked else "fast"]
    if not q:
        return items,[0]*len(items),0
    assert ask.eligible(items,clue.full)
    key,votes = q
    k = soft.KEYS.index(key)
    assert not re.search(ask.AXES[k].mentioned,clue.full)
    assert len(votes)==len(items) and set(votes)<={-1,0,1}
    assert votes[0] and -votes[0] in votes[:4]
    answer = c["answers"][k] if c["target"] else "?"
    return items,votes,{"+":1,"-":-1,"?":0}[answer]


def hit(rank):
    return np.array([rank==1,0<rank<=3,bool(rank)],float)


def compare(rows,cases,names,checked):
    hits,elapsed,overhead = [],[],[]
    fp = asked = answered = wrong_questions = 0
    for r,c in zip(rows,cases):
        items,v,side = base(r,c,checked)
        q = r["checked" if checked else "fast"]
        ids = [x["id"] for x in items]
        sims = [x["similarity"] for x in items]
        elapsed.append(r["search_ms"]+(r["verify_ms"] if checked else 0))
        overhead.append(r["checked_ms" if checked else "ask_ms"])
        orders = {}
        for tier in TIERS:
            for sign,label in ((1,tier),(-1,tier+"_wrong")):
                idx = soft.order(v,side*sign,tier,sims)
                assert sorted(idx)==list(range(len(ids)))
                orders[label] = [ids[j] for j in idx]
        assert soft.order(v,0,"skip",sims)==list(range(len(ids)))
        if not c["target"]:
            fp += bool(ids)
            wrong_questions += bool(q)
            continue
        asked += bool(q)
        answered += bool(side)
        target = names.index(c["target"])
        orders["skip"] = ids
        scores = {k:hit(a.index(target)+1 if target in a else 0) for k,a in orders.items()}
        for tier in TIERS:
            scores[tier+"_mixed"] = .5*scores["skip"]+.4*scores[tier]+.1*scores[tier+"_wrong"]
        hits.append(scores)
    mat = {key:np.stack([r[key] for r in hits]) for key in hits[0]}
    counts = {k:a.sum(0).round(3).tolist() for k,a in mat.items()}
    assert all(v[2]==counts["skip"][2] for v in counts.values())
    differences = {}
    for k in mat:
        ref = "sure"+k[k.index("_"):] if "_" in k else "sure"
        delta = (mat[k]-mat[ref])[:,0]
        differences[k] = dict(net=round(float(delta.sum()),3),ci_pp=ci(delta),
                              gains=int((delta>0).sum()),losses=int((delta<0).sum()))
    regular = {k:bool(not checked and differences[k+"_wrong"]["net"]>=4 and
                      differences[k]["net"]>=-3) for k in ("likely","low")}
    return dict(counts=counts,differences=differences,asked=asked,answered=answered,fp=fp,
                neg_asked=wrong_questions,regular=regular,base_ms=time_stats(elapsed),
                ask_ms=time_stats(overhead),total_ms=time_stats(np.add(elapsed,overhead)))


def recovery(rows,cases,names,tier):
    cap = 2 if tier=="sure" else 1
    missing = can_reply = in_pool = neg = neg_items = added = 0
    recovered,raw,matched,wrong,delays = [],[],[],[],[]
    for r,c in zip(rows,cases):
        i = r["i"]
        items,votes,side = base(r,c,False)
        pool = r["pool"]
        if r["fast"]:
            delays.append(r["more_ms"])
        def picks(d):
            return [pool[j] for j in soft.extra(r["votes"],d,tier)]
        if not c["target"]:
            worst = max(len(picks(1)),len(picks(-1)))
            neg += worst>0
            neg_items += worst
            continue
        target = names.index(c["target"])
        supplement = picks(side)
        added += len(supplement)
        if target in r["ids"]:
            continue
        missing += 1
        can_reply += bool(side)
        in_pool += bool(side and target in pool)
        if target in supplement:
            recovered.append(i)
        if side and target in pool[:cap]:
            raw.append(i)
        if target in pool[:len(supplement)]:
            matched.append(i)
        if target in picks(-side):
            wrong.append(i)
    cost = time_stats(delays)
    return dict(missing=missing,can_reply=can_reply,in_pool=in_pool,recovered=recovered,raw=raw,
                same_n=matched,reverse=wrong,neg_worst=neg,neg_items=neg_items,added=added,ms=cost,
                regular=bool(tier=="sure" and len(recovered)>=3 and len(recovered)>len(raw)
                             and neg<=2 and cost["p90"]<=350))


def report(rows):
    _,cases,names = manifest()
    assert [r["i"] for r in rows]==list(range(160))
    for row in rows:
        ids,pool = row["ids"],row["pool"]
        assert len(set(ids+pool))==len(ids+pool) and all(0<=i<len(names) for i in ids+pool)
        assert len(ids)==len(row["sims"])<=8 and len(row["scores"])==min(len(ids),4)
        assert row["sims"]==sorted(row["sims"],reverse=True)
        assert len(row["votes"])==len(pool)<=24 and set(row["votes"])<={-1,0,1}
        assert row["fast"] or not pool and not row["more_ms"]
        assert not row["weak"] or not row["checked"]
        assert row["peak"]>0 and all(0<=v<1e6 for k,v in row.items() if k.endswith("_ms"))
    return dict(fast=compare(rows,cases,names,False),checked=compare(rows,cases,names,True),
                supplement={k:recovery(rows,cases,names,k) for k in TIERS[:2]},
                peak=max(r["peak"] for r in rows))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path,nargs="?",default=PUBLIC/"soft-results.jsonl")
    print(json.dumps(report([json.loads(line) for line in p.parse_args().results.read_bytes().splitlines()])))
