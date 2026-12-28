"""Audit object associations on the two attribute sets. No prop ground truth used."""
import json
from .attribute_data import DEST, EXTRA, OUT
from .attribute_results import ROOT, trials
from .attribute_study import previous, image
from .attributes import description
from .interaction import request,link
from .grounding import Grounder,iou


def jobs():
    for source in ("records","confirm"):
        for row in trials(previous(ROOT/(source+".jsonl"))):
            desc=description(row["query"])
            obj=request(desc)
            if obj and row["split"]!="dev":
                yield row,desc,obj


def run():
    import torch
    torch.set_num_threads(4)
    detector=Grounder()
    path=OUT/"props.jsonl"
    done=previous(path)
    tasks=list(jobs())
    assert [(v["image"],v["index"]) for v in done]==[(r["image"],r["index"]) for r,d,o in tasks[:len(done)]]
    with path.open("a",encoding="utf8") as f:
        for row,desc,obj in tasks[len(done):]:
            frame=image(row["image"],EXTRA if row["split"]=="confirm" else DEST)
            items=detector.detect(frame,obj)
            print(json.dumps(dict(image=row["image"],index=row["index"],items=items)),file=f,flush=True)


def audit(rows):
    stats=dict(n=0,shown=0,person_hits=0,linked_person_hits=0)
    for (r,d,o),v in zip(jobs(),rows,strict=True):
        assert (v["image"],v["index"])==(r["image"],r["index"])
        b=r["boxes"]["auto"]
        linked=bool(b and link(b,v["items"],d))
        hit=bool(b and iou(b,r["ref"])>=.5)
        stats["n"]+=1
        stats["shown"]+=linked
        stats["person_hits"]+=hit
        stats["linked_person_hits"]+=hit and linked
    assert stats["n"]==24
    return stats


if __name__=="__main__":
    import sys
    path=ROOT/"props.jsonl"
    if "--build" in sys.argv:
        run()
        audit(previous(OUT/path.name))
        path.write_bytes((OUT/path.name).read_bytes().replace(b"\r\n",b"\n"))
    print(audit(previous(path)))
