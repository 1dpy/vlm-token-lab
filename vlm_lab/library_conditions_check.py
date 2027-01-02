"""Recompute all condition decisions from public, per-query numeric scores."""
import argparse
import json
import math

import numpy as np

from . import library_conditions as cc, library_rerank as rr
from .library_conditions_eval import AXES, ROOT, MANIFEST, manifest, signature
from .library_match import decide

METHODS = ("fast", "strict", "verify", "threshold", "fold_only", "conditions")


def replay(c, row):
    hints, parts = cc.plan(c["q"])
    assert bool(hints.optional) == row["optional"] and [k for k,v in parts] == row["parts"]
    sims, whole = row["sims"], row["scores"]
    n, initial = row["n"], row["initial"]
    assert len(sims) == n <= 8 and len(whole) == min(4, n)
    assert 0 <= initial <= n and 0 <= row["strict_rank"] <= row["strict_n"] <= min(n, 4)
    assert row["strict_rank"] == (initial if initial <= row["strict_n"] else 0)
    assert c["target"] or not initial
    rows = [dict(id=i, kind="album", similarity=x) for i,x in enumerate(sims)]
    order, orig = decide(rows, whole) if n else ([],False)
    if rr.eligible(rows,hints.main):
        order = rows
    ids = [x["id"] for x in order]
    assert ids == row["order"] and orig == row["weak"]
    active = sum(x>=0 for x in whole) if parts else 0
    matrix = row["checks"]
    assert len(matrix) == active and all(len(v)==len(parts) for v in matrix)
    assert row["batches"] == math.ceil(active*len(parts)/4)
    out, folded = cc.decide(ids,whole,matrix) if n else ([],False)
    assert folded == row["folded"] and out == row["revised"]
    assert not orig or folded
    assert all(math.isfinite(row[k]) and row[k] >= 0 for k in
               ("quick_ms","strict_ms","whole_ms","extra_ms","quick_peak","whole_peak","extra_peak"))
    def result(order, hidden=False):
        return (0,False) if hidden else (order.index(initial-1)+1 if initial else 0, bool(order))
    return dict(fast=(initial,bool(n)), strict=(row["strict_rank"],bool(row["strict_n"])),
                verify=result(ids,orig), threshold=result(ids,not whole or max(whole)<2),
                fold_only=result(ids,folded), conditions=result(out,folded))


def interval(values):
    x = np.array(values,dtype=float)
    samples = np.random.default_rng(27134).choice(x,(10000,len(x))).mean(1)
    return np.round(100*np.percentile(samples,[2.5,97.5]),3).tolist()


def summarize(cases,rows,info):
    assert len(cases)==len(rows)==168 and [x["i"] for x in rows]==list(range(len(cases)))
    table = [replay(c,r) for c,r in zip(cases,rows)]
    pos, hard = list(range(0,128,2)), list(range(1,128,2))
    def metrics(group, method):
        cases_m = [table[i][method] for i in group]
        return dict(n=len(group), shown=sum(int(v) for _,v in cases_m),
                    first=sum(rank==1 for rank,_ in cases_m),
                    three=sum(0<rank<=3 for rank,_ in cases_m),
                    recall=sum(rank>0 for rank,_ in cases_m))
    def paired(method):
        return [int(table[i][method][0]>0 and not table[i+1][method][1]) for i in pos]
    reports = {}
    for m in METHODS:
        p = metrics(pos,m)
        p["not_found"] = len(pos)-p["recall"]
        p["hidden_target"] = sum(rows[i]["initial"]>0 and not table[i][m][1] for i in pos)
        reports[m] = dict(positive=p, hard_fp=metrics(hard,m)["shown"],
                          absent_fp=metrics(range(152,168),m)["shown"],
                          axis_fp={a:metrics([i for i in hard if cases[i]["axis"]==a],m)["shown"] for a in AXES},
                          both=sum(paired(m)), soft=metrics(range(128,152),m),
                          soft_true=metrics(range(128,152,2),m), soft_wrong=metrics(range(129,152,2),m))
    def change(ix,field):
        return [int(field(*table[i]["conditions"]))-int(field(*table[i]["verify"])) for i in ix]
    fp = change(hard,lambda r,v:not v)
    success = [a-b for a,b in zip(paired("conditions"),paired("verify"))]
    hit = change(pos,lambda r,v:r==1)
    ci = dict(hard_fp_drop=interval(fp), both_gain=interval(success), positive_top1_gain=interval(hit),
              recall_gain=interval(change(pos,lambda r,v:r>0)))
    def ms(values):
        return np.round(np.percentile(values,[50,90]),3).tolist()
    times = {}
    for label, keys in dict(fast=["quick_ms"], strict=["strict_ms"], verify=["quick_ms","whole_ms"],
                            conditions=["quick_ms","whole_ms","extra_ms"], extra=["extra_ms"]).items():
        times[label] = ms([sum(r[k] for k in keys) for r in rows])
    used = [r for r in rows if r["checks"]]
    if used:
        times.update(active_extra=ms([r["extra_ms"] for r in used]),cache=ms([r["cache_ms"] for r in used]))
    cost = dict(whole_batches=sum(bool(r["n"]) for r in rows), whole_pairs=sum(len(r["scores"]) for r in rows),
                triggered=len(used), extra_batches=sum(r["batches"] for r in rows),
                extra_pairs=sum(sum(map(len,r["checks"])) for r in rows),
                fast_peak=max(r["quick_peak"] for r in rows),
                verify_peak=max(max(r["whole_peak"],r["quick_peak"]) for r in rows),
                total_peak=max(max(r["extra_peak"],r["whole_peak"],r["quick_peak"]) for r in rows))
    old, new = reports["verify"], reports["conditions"]
    gate = dict(reduced=old["hard_fp"]-new["hard_fp"]>=5, ci=ci["hard_fp_drop"][0]>0,
                positive=all(new["positive"][k]>=old["positive"][k]-1 for k in ("first","three","recall")),
                soft=new["soft"]["recall"]>=old["soft"]["recall"]-1,
                absent=new["absent_fp"]<=old["absent_fp"], vs_simple=new["both"]>reports["threshold"]["both"],
                p90=times["conditions"][1]-times["verify"][1]<=1500, peak=cost["total_peak"]<7168)
    return dict(methods=reports,ci95_pp=ci,
                changes=dict(first_up=hit.count(1),first_down=hit.count(-1),
                             pair_up=success.count(1),pair_down=success.count(-1),
                             changed_cases=[i+1 for i,t in enumerate(table) if t["verify"]!=t["conditions"]]),
                latency_ms=times,cost=cost,setup=info,gate=gate,eligible=all(gate.values()))


def evaluate(public=True):
    _,cases = manifest()
    prefix = MANIFEST.parent if public else ROOT
    stem = "conditions-" if public else ""
    records = [json.loads(x) for x in (prefix/(stem+"results.jsonl")).read_bytes().splitlines()]
    info = json.loads((prefix/(stem+"cost.json")).read_bytes())
    assert info["sig"]==signature()
    return summarize(cases,records,info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", action="store_true",help="Use the committed records without models")
    args = parser.parse_args()
    summary = json.dumps(evaluate(args.public),indent=2)
    if not args.public:
        (ROOT/"summary.json").write_text(summary+"\n",encoding="utf8")
    print(summary)
