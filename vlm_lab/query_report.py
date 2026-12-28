"""Build a self-contained local viewer. Do not publish the generated material."""
from pathlib import Path
from base64 import b64encode
import hashlib
import json

from .question_frames import phrase
from .get_moments import ROOT as VIDEO
from .group_hold import DEST
from .group_results import ROOT, load, evaluate, iou, ZONES
from .moment_results import ROOT as MOMENTS

OUT=Path("runs/18 问题选帧与同类定位.html")


def report():
    videos=json.loads((VIDEO/"action_localization.json").read_bytes())
    frames=load(MOMENTS/"frames.jsonl")
    trials=[]
    for r in frames:
        if r["split"]!="test":
            continue
        item=videos[r["row"]]
        assert r["source"]==Path(item["video"]).stem
        trials.append(dict(**r,action=phrase(item["question"]),
                           negative=phrase(videos[r["other"]]["question"]),
                           candidates=item["candidates"]))
    photos={}
    boxes=[]
    for r in load(ROOT/"hold.jsonl"):
        code=r["image"]
        jpg=(DEST/(code+".jpg")).read_bytes()
        assert hashlib.sha256(jpg).hexdigest()==r["sha256"]
        photos[code]="data:image/jpeg;base64,"+b64encode(jpg).decode("ascii")
        for g,i,old,new in evaluate(r):
            if g not in ("order","zone"):
                continue
            ref=r["references"][i]
            x,y=(max(0,min(2,int(1.5*(ref[j]+ref[j+2])))) for j in (0,1))
            label=f"从左数第{i+1}个" if g=="order" else ZONES[3*y+x]+"的"
            def pick(items):
                return items[0]["box"] if items else None
            a,b=pick(old),pick(new)
            boxes.append(dict(id=code,group=g,q=label+r["query"],ref=ref,a=a,b=b,
                              old=iou(a,ref) if a else 0,new=iou(b,ref) if b else 0))
    data=dict(videos=trials,frames=json.loads((MOMENTS/"summary.json").read_bytes()),
              photos=photos,boxes=boxes,stats=json.loads((ROOT/"hold-summary.json").read_bytes()))
    assert len(photos)==96 and len(trials)==160 and len(boxes)==470
    page=Path(__file__).with_suffix(".html").read_text("utf8")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(page.replace("/*DATA*/null",json.dumps(data,ensure_ascii=False).replace("<","\\u003c")),encoding="utf8")
    print(OUT)


if __name__=="__main__":
    report()
