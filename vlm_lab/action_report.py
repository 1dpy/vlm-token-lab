"""Local-only answer viewer. Originals, previews and generated text stay outside Git."""
from base64 import b64encode
import hashlib
from io import BytesIO
import json
from pathlib import Path

from .action_data import DEST,CHECK
from .attribute_data import EXTRA
from .attribute_study import previous
from .person_results import PUBLIC,encode,audit,order
from .person import weights,render
from .attributes import description
from .zh_results import PUBLIC as QA,local,references,audit as audit_zh
from .zh_cache import fetch
from .zh_cases import tasks
from .story import pick,policy
from .flow import hint,camera_note

REPORT=Path("runs/20 动作定位与中文视频问答.html")


def uri(data):
    return "data:image/jpeg;base64,"+b64encode(data).decode("ascii")


def pic(frame):
    frame=frame.copy()
    frame.thumbnail((255,185))
    f=BytesIO()
    frame.save(f,format="JPEG",quality=82)
    return uri(f.getvalue())


def photos():
    dev=previous(PUBLIC/"dev.jsonl")
    test=previous(PUBLIC/"test.jsonl")
    check=previous(PUBLIC/"check.jsonl")
    assert audit(dev,test,check)==json.loads((PUBLIC/"summary.json").read_bytes())
    rows=[r for r in dev if r["split"]=="confirm"]+test+check
    by={r["image"]:r for r in rows}
    images={}
    cases=[]
    for v in encode(rows):
        row=by[v["image"]]
        item=row["items"][v["index"]]
        key=v["image"]
        if key not in images:
            path={"new":DEST,"check":CHECK,"confirm":EXTRA}[row["split"]]
            data=(path/(key+".jpg")).read_bytes()
            assert hashlib.sha256(data).hexdigest()==row["sha256"]
            images[key]=uri(data)
        ids=order(v,weights())
        full=[dict(box=v["old"])] if v["old"] else []
        boxes=render(full,[],description(v["query"]),row["people"],item["detail"])
        assert len(ids)==len(boxes)
        for j,b in zip(ids,boxes,strict=True):
            assert all(abs(a-c)<1e-6 for a,c in zip(v["boxes"][j],b["box"],strict=True))
        cases.append(dict(id=key,split=v["split"],q=v["query"],ref=v["ref"],old=v["old"],
                          before=float(v["y"][0]) if v["old"] else 0,
                          scores=[float(v["y"][j]) for j in ids],choices=boxes))
    return images,cases


def videos():
    refs=references()
    records=previous(QA/"scores.jsonl")
    assert audit_zh(records)==json.loads((QA/"summary.json").read_bytes())
    scores={(r["variant"],r["code"]):r for r in records}
    def outputs(variant):
        result={}
        for v in local(variant):
            record=scores[variant,v["code"]]
            assert record["sha"]==v["sha"]
            result[v["code"]]=dict(a=v["text"],grade=record["grade"],limited=v["limited"],
                                   code=v["code"],sha=v["sha"])
        return result
    base={**outputs("base"),**outputs("control")}
    strip=outputs("strip")
    motion=outputs("motion")
    check=outputs("combined")
    cases=[]
    previews={}
    for r in tasks()+tasks(True):
        k=str(r["key"])
        frames,times,_,_=fetch(r)
        preview=pick(times)
        previews[k]=[dict(at=round(times[j],2),url=pic(frames[j])) for j in preview]
        method=policy(r["q"])
        if r["split"]=="check":
            (strip if method=="strip" else motion)[k]=check[k]
        if method=="motion":
            guide=hint(frames,r["q"],"direction")
            motion[k]["note"]=camera_note(r["q"],guide,motion[k]["a"])
        cases.append(dict(id=r["source"],key=k,group=r["group"],q=r["q"],ref=refs[k],base=base[k],
                          strip=strip.get(k),motion=motion.get(k),method=method,count=len(frames),split=r["split"]))
        if r["follow"]:
            cases.append(dict(id=r["source"],key=k,group="scene",q=r["follow"],ref=refs[k+"s"],
                              base=base[k+"s"],count=len(frames),split=r["split"],
                              history=[r["q"],base[k]["a"]]))
    assert len(cases)==161
    return previews,cases


def report():
    images,people=photos()
    previews,answers=videos()
    data=dict(images=images,people=people,previews=previews,answers=answers)
    page=Path(__file__).with_suffix(".html").read_text("utf8")
    css=Path(__file__).with_name("query_report.html").read_text("utf8").split("<style>")[1].split("</style>")[0]
    html=page.replace("/*THEME*/",css).replace("/*DATA*/null",json.dumps(data,ensure_ascii=False).replace("<","\\u003c"))
    REPORT.write_text(html,encoding="utf8")
    print(REPORT,len(images),len(answers))


if __name__=="__main__":
    report()
