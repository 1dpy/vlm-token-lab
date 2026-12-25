"""Post-hoc diagnostic on a single GQA development question, never a deployable rule."""
import argparse
import json
from pathlib import Path
import random

from PIL import Image

from .diagnostics import overlap
from .gqa import ROOT
from .results import load


def design(kept, scores, box_cells, width, height):
    """Enumerate all initially absent 3x4 blocks fully inside the unpadded image."""
    base = set(kept)
    if len(base)!=200 or len(scores)!=576 or len(box_cells)!=12 or base & set(box_cells):
        raise ValueError("A completely missed 12-cell block and 200 unique retained cells are required")
    edge=max(width,height)
    dx,dy=(edge-width)//2,(edge-height)//2
    def block(y,x):
        return [24*i+j for i in range(y,y+3) for j in range(x,x+4)]
    y0,x0=divmod(min(box_cells),24)
    if list(box_cells)!=block(y0,x0):
        raise ValueError("Expected a 3x4 target")
    controls=[]
    for y in range(22):
        for x in range(21):
            if (x*edge/24<dx or (x+4)*edge/24>dx+width or
                    y*edge/24<dy or (y+3)*edge/24>dy+height):
                continue
            rect=block(y,x)
            if not (base | set(box_cells)).intersection(rect):
                controls.append(rect)
    victims = {"lowest":sorted(base, key=lambda k:(scores[k],k))[:12]}
    for seed in (17,43):
        victims[str(seed)] = sorted(random.Random(seed).sample(sorted(base),12))
    return controls,victims


def run(out):
    from .llava import Runner
    from .policy import Policy
    cfg=Policy(**load(Path("examples/gqa/design.json"))["config"])
    pair=next(p for p in load(ROOT/"pairs.json") if p["image"]=="2341884")
    if pair["split"]!="dev":
        raise ValueError("Use only the selected development example")
    q=next(a for a in pair["items"] if a["qid"]=="04932395")
    record=next(r for r in load(Path("examples/image-transfer/records.json")) if r["image"]==pair["image"])
    row=next(r for r in record["rows"] if r["qid"]==q["qid"])
    ref=row["modes"]["single"]
    with Image.open(ROOT/(pair["image"]+".jpg")) as image:
        im=image.convert("RGB")
    target=[i for i,w in enumerate(overlap(q["box"],*im.size)) if w>0]
    controls,victims=design(ref["kept"],row["score"],target,*im.size)
    runner=Runner()
    def predict(ids=None):
        if ids is None:
            answer=runner.run(im,q["question"],"full",limit=12)
        else:
            answer=runner.run(im,q["question"],"swap",cfg,200,override=sorted(ids),limit=12)
        return dict(prediction=answer["prediction"],ids=answer["ids"],
                    correct=answer["prediction"].strip().lower()==q["answer"].lower())
    full=predict()
    original=predict(ref["kept"])
    if original["ids"]!=ref["ids"]:
        raise RuntimeError("The source prediction does not replay exactly.")
    data=dict(qid=q["qid"],full=full,baseline=original,target=target,controls=controls,trials={})
    for key,removed in victims.items():
        retained=set(ref["kept"])-set(removed)
        answers=[predict(retained.union(b)) for b in [target,*controls]]
        data["trials"][key]=dict(removed=removed,target=answers[0],controls=answers[1:])
        print(key, answers[0]["prediction"],[a["prediction"] for a in answers[1:]],flush=True)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("runs/region-case.json"))
    run(parser.parse_args().out)
