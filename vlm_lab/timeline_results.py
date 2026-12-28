"""Recompute selections, time hints and paired comparisons from numeric records."""
import json
from pathlib import Path
import numpy as np

from .moment_results import compare
from .timeline import timeline

ROOT=Path("examples/timeline")
OLD=Path("examples/moments/frames.jsonl")


def load(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def paired(pairs):
    diffs=[int(a)-int(b) for a,b in pairs]
    return dict(gain=diffs.count(1),loss=diffs.count(-1),**compare([(v,1) for v in diffs]))


def results(rows):
    refs=[r for r in load(OLD) if r["split"]=="test"]
    assert len(rows)==len(refs)==160
    correct=[]
    coverage=[]
    for r,ref in zip(rows,refs,strict=True):
        assert r["row"]==ref["row"] and r["source"]==ref["source"]
        assert r["tokens"]==ref["tokens"]["question"]==ref["tokens"]["uniform"]
        f=r["features"]
        assert np.allclose(f["times"],ref["times"],atol=1.e-5)
        primary=timeline(f["raw"],f["motion"],f["times"])
        assert primary==r["layout"]
        assert timeline(f["other"],f["motion"],f["times"])["peak"]==r["distractor"]
        assert sorted(r["order"])==list("ABCD")
        pred={**ref["predictions"],**r["predictions"]}
        assert all(v in (None,*"ABCD") for v in pred.values())
        # Diagnostic only. Map a diffuse retrieval curve to the 'throughout' option.
        peak=primary["peak"]
        pred["retrieval"]=r["order"][3 if peak is None else peak]
        correct.append({k:v==ref["correct"] for k,v in pred.items()})
        if len(ref["targets"])<36:
            coverage.append(len(set(primary["picks"])&set(ref["targets"])))
    assert len(coverage)==120
    return dict(n=len(rows),tokens=sum(r["tokens"] for r in rows),
                invalid={k:sum(r["predictions"][k] is None for r in rows) for k in rows[0]["predictions"]},
                correct={k:sum(c[k] for c in correct) for k in correct[0]},
                time_vs={k:paired([(c["time"],c[k]) for c in correct]) for k in correct[0] if k!="time"},
                coverage_vs_question=paired([(c["coverage"],c["question"]) for c in correct]),
                frame_hits=sum(coverage),no_hit=coverage.count(0))


def main():
    import sys
    path=ROOT/"answers.jsonl"
    summary=ROOT/"summary.json"
    if "--build" in sys.argv:
        records=load(Path("runs/timeline/answers.jsonl"))
        stats=results(records)
        ROOT.mkdir(parents=True,exist_ok=True)
        path.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in records),encoding="utf8")
        summary.write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
    else:
        stats=results(load(path))
        assert stats==json.loads(summary.read_bytes())
    print(stats)


if __name__=="__main__":
    main()
