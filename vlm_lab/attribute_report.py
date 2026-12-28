"""Generate a local-only interactive review of every validation example."""
from base64 import b64encode
import hashlib
import json
from pathlib import Path
from .attribute_data import DEST,EXTRA
from .attribute_results import ROOT as IMAGES, trials, results
from .get_moments import ROOT as VIDEO
from .grounding import iou
from .question_frames import phrase
from .timeline_results import OLD, ROOT, load
from .vote_results import calibration, evaluate

OUT=Path("runs/19 局部放大与视频判时.html")


def report():
    ref={r["row"]:r for r in load(OLD)}
    answers=load(ROOT/"answers.jsonl")
    summary,pred=evaluate(ref,calibration(load(ROOT/"dev.jsonl"),ref),answers)
    assert summary==json.loads((ROOT/"vote-summary.json").read_bytes())
    original=json.loads((VIDEO/"action_localization.json").read_bytes())
    video=[]
    for row,res in zip(answers,pred,strict=True):
        i=row["row"]
        r=ref[i]
        item=original[i]
        assert r["source"]==Path(item["video"]).stem and res["row"]==i
        video.append(dict(id=r["source"],q=phrase(item["question"]),answer=row["order"].index(r["correct"]),
                          methods=[row["order"].index(res[k]) if res[k] else -1
                                   for k in ("uniform","question","coverage","visual","joint")],
                          flags=row["layout"]["reasons"],original=r["indices"]["question"],
                          uniform=r["indices"]["uniform"],picks=row["layout"]["picks"],
                          raw=row["features"]["raw"],times=r["times"],targets=r["targets"],
                          old=res["question"]==r["correct"],new=res["joint"]==r["correct"]))
    photos={}
    image=[]
    records=load(IMAGES/"records.jsonl")
    assert results(records)==json.loads((IMAGES/"summary.json").read_bytes())
    extra=load(IMAGES/"confirm.jsonl")
    assert results(extra,True)==json.loads((IMAGES/"confirm-summary.json").read_bytes())
    for t in trials(records+extra):
        if t["split"]=="dev":
            continue
        code=t["image"]
        if code not in photos:
            jpg=((DEST if t["split"]=="hold" else EXTRA)/(code+".jpg")).read_bytes()
            assert hashlib.sha256(jpg).hexdigest()==next(v["sha256"] for v in records+extra if v["image"]==code)
            photos[code]="data:image/jpeg;base64,"+b64encode(jpg).decode("ascii")
        boxes=t["boxes"]
        scores={k:iou(b,t["ref"]) if b else 0 for k,b in boxes.items()}
        image.append(dict(id=code,q=t["query"],ref=t["ref"],group=t["group"],views=t["views"],
                          scores=scores,boxes=boxes,old=scores["previous"]>=.5,new=scores["auto"]>=.5,
                          conflict=bool(t["checks"]),split=t["split"]))
    assert len(photos)==144 and len(image)>163 and len(video)==160
    data=dict(video=video,image=image,photos=photos)
    page=Path(__file__).with_suffix(".html").read_text("utf8")
    css=Path(__file__).with_name("query_report.html").read_text("utf8").split("<style>")[1].split("</style>")[0]
    html=page.replace("/*THEME*/",css).replace("/*DATA*/null",json.dumps(data,ensure_ascii=False).replace("<","\\u003c"))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(html,encoding="utf8")
    print(OUT)


if __name__=="__main__":
    report()
