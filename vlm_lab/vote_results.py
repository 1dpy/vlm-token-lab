"""Fit only the 40-source split, then audit the eight-frame answer readout."""
import json
from pathlib import Path

from .time_vote import fit, decide, temporal_inputs
from .timeline_results import ROOT, OLD, load, paired


def signal(record,field="raw"):
    f=record["features"]
    return temporal_inputs(f[field],f["motion"],f["times"])


def calibration(dev,ref):
    assert len(dev)==len(set(t["row"] for t in dev))==40
    assert all(ref[r["row"]]["split"]=="dev" and ref[r["row"]]["source"]==r["source"] for r in dev)
    assert all(r["split"]=="dev" and r["correct"]==ref[r["row"]]["correct"] for r in dev)
    examples=[]
    for r in dev:
        order=r["order"]
        assert sorted(order)==list("ABCD")
        examples.append((signal(r), order.index(r["predictions"]["coverage"]),order.index(ref[r["row"]]["correct"])))
    return dict(joint=fit(examples),visual=fit([(info,None,k) for info,_,k in examples]))


def evaluate(ref,weights,records):
    assert len(records)==len(set(t["row"] for t in records))==160
    scores=[]
    predictions=[]
    for r in records:
        other=ref[r["row"]]
        assert other["split"]=="test" and r["source"]==other["source"]
        order=r["order"]
        info=signal(r)
        vote=order.index(r["predictions"]["coverage"])
        peak=r["layout"]["peak"]
        result=dict(**other["predictions"],**r["predictions"],
                    retrieval=order[3 if peak is None else peak],
                    visual=order[decide(info,None,weights["visual"])],
                    wrong_curve=order[decide(signal(r,"other"),vote,weights["joint"])],
                    joint=order[decide(info,vote,weights["joint"])])
        scores.append({k:int(v==other["correct"]) for k,v in result.items()})
        predictions.append(dict(row=r["row"],**result))
    return dict(n=len(records),correct={k:sum(r[k] for r in scores) for k in scores[0]},
                joint_vs={k:paired([(r["joint"],r[k]) for r in scores]) for k in scores[0] if k!="joint"},
                retrieval_vs={k:paired([(r["retrieval"],r[k]) for r in scores]) for k in ("uniform","question")},
                visual_vs={k:paired([(r["visual"],r[k]) for r in scores]) for k in ("uniform","question")},
                changed=sum(r["joint"]!=r["coverage"] for r in predictions)),predictions


def main():
    import sys
    ref={r["row"]:r for r in load(OLD)}
    dev=ROOT/"dev.jsonl"
    summary=ROOT/"vote-summary.json"
    if "--build" in sys.argv:
        records=[dict(r,split=ref[r["row"]]["split"],correct=ref[r["row"]]["correct"])
                 for r in load(Path("runs/timeline/dev.jsonl"))]
        calibration(records,ref)
        dev.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in records),encoding="utf8")
    weights=calibration(load(dev),ref)
    stats,_=evaluate(ref,weights,load(ROOT/"answers.jsonl"))
    if "--build" in sys.argv:
        summary.write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
    assert stats==json.loads(summary.read_bytes())
    print(stats)


if __name__=="__main__":
    main()
