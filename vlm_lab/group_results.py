"""Re-run both rankers from saved raw proposals and bootstrap by image."""
import argparse
import json
from pathlib import Path

from .grounding import iou, rank, target, ZONES
from .instances import resolve, by_zone
from .moment_results import compare

ROOT = Path("examples/instances")


def load(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def build(cpu_base=False):
    from .group_study import cases, OUT
    seen = set()
    records = []
    aux = "base-cpu.jsonl" if cpu_base else "base.jsonl"
    for sample, tiny, base in zip(cases(), load(OUT/"tiny.jsonl"), load(OUT/aux), strict=True):
        assert tiny["image"] == base["image"] == sample["image"] not in seen
        seen.add(sample["image"])
        records.append(dict(**sample,tiny=tiny["items"],base=base["items"]))
    return records


def evaluate(r, secondary=True):
    noun = r["query"]
    req = target(noun+"在哪里？")
    assert req and req.name==noun and not req.side
    tiny, base = r["tiny"], r["base"] if secondary else []
    old = rank(tiny,req)
    new = resolve(tiny,base,req)
    if r["group"]!="order":
        yield r["group"],0,old,new
        return
    # The old parser had no support for ordinals. Supply the same ordinal to
    # both rankers by sorting the old detector's actual displayed proposals.
    ordered = sorted(old,key=lambda b:b["box"][0]+b["box"][2])
    for i in range(len(r["references"])):
        req = target(f"从左往右第{i+1}个{noun}在哪里？")
        assert req and req.ordinal==i+1
        yield "order",i,ordered[i:i+1],resolve(tiny,base,req)
        yield "hard",i,ordered[i:i+1],resolve(tiny,base,req,hard_order=True)
        yield "name",i,old,new
        # Simulate a user specifying ONE of nine cells, never exact coordinates.
        # Give the previous proposals exactly the same coarse clue.
        ref=r["references"][i]
        x,y=(max(0,min(2,int(1.5*(ref[j]+ref[j+2])))) for j in (0,1))
        req=target(f"{ZONES[3*y+x]}的{noun}在哪里？")
        assert req and req.zone==(x,y)
        prior=[]
        if old:
            _,box=by_zone([(b["score"],b["box"]) for b in old],req.zone)
            prior=[dict(box=box)]
        yield "zone",i,prior,resolve(tiny,base,req)
    for direction, i in [("左",0),("右",len(r["references"])-1)]:
        req = target(f"最{direction}边的{noun}在哪里？")
        assert req and req.side==direction
        yield "ends",i,rank(tiny,req),resolve(tiny,base,req)


def scores(boxes, reference):
    values = [iou(b["box"],reference) for b in boxes]
    first = values[0] if values else 0.
    return [int(first>=.5),int(first>=.75),int(max(values,default=0.)>=.5),int(not boxes),first,len(values)]


def results(rows,hold=False):
    from collections import Counter,defaultdict
    expected={"order":96} if hold else {"old":128,"new":128,"order":89}
    assert Counter(r["group"] for r in rows)==expected
    assert len({r["image"] for r in rows})==len(rows)
    summary = {}
    trials = defaultdict(list)
    for r in rows:
        assert 1<=len(r["references"])<=5
        for pair, single in zip(evaluate(r),evaluate(r,False),strict=True):
            g,i,old,new=pair
            assert single[:2]==pair[:2]
            trials[g].append((r["image"],[scores(p,r["references"][i]) for p in (old,single[3],new)]))
    for g,items in trials.items():
        stats = dict(n=len(items))
        for k,method in enumerate(["old","tiny","pair"]):
            total = [sum(col) for col in zip(*(s[k] for _,s in items))]
            stats[method] = dict(hit=total[0],strict=total[1],any=total[2],missing=total[3],
                                 mean_iou=round(total[4]/len(items),5),boxes=total[5])
        for k,label in [(2,"pair"),(1,"tiny")]:
            delta = defaultdict(list)
            for image,s in items:
                delta[image].append(s[k][0]-s[0][0])
            stats[label].update(gain=sum(v.count(1) for v in delta.values()),
                                loss=sum(v.count(-1) for v in delta.values()),
                                delta=compare([(sum(v),len(v)) for v in delta.values()]))
        stats["images"]=len(delta)
        summary[g]=stats
    if not hold:
        assert summary["old"]["old"]["hit"]==78
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--build",action="store_true")
    parser.add_argument("--cpu-base",action="store_true")
    parser.add_argument("--hold",action="store_true")
    args=parser.parse_args()
    path=ROOT/("hold.jsonl" if args.hold else "rows.jsonl")
    summary=ROOT/("hold-summary.json" if args.hold else "summary.json")
    if args.build:
        rows=load(Path("runs/group/hold.jsonl")) if args.hold else build(args.cpu_base)
        stats=results(rows,args.hold)
        ROOT.mkdir(parents=True,exist_ok=True)
        path.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows),encoding="utf8")
        summary.write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
    else:
        rows=load(path)
        stats=results(rows,args.hold)
        assert stats==json.loads(summary.read_bytes())
    if args.hold:
        assert {r["image"] for r in rows}.isdisjoint(r["image"] for r in load(ROOT/"rows.jsonl"))
    for g,s in stats.items():
        print(g,s["n"],[(k,s[k]["hit"],s[k]["any"],s[k].get("delta")) for k in ("old","tiny","pair")])


if __name__=="__main__":
    main()
