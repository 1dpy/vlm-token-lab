"""Generate an offline viewer. Photos and model replies only stay in runs/."""
from pathlib import Path
import json
from .action_report import uri,pic
from .rank_results import PUBLIC,trials,previous
from .action_data import FRESH
from .direction_results import PUBLIC as D,OUT,correct,load
from .sealed import digest
from .movement import response
from .tracking import decide
from .subject_track import movement

REPORT=Path("runs/21 多人动作排序与运动方向.html")


def build():
    raw=previous(PUBLIC/"fresh.jsonl")
    shots={}
    for r in raw:
        data=(FRESH/(r["image"]+".jpg")).read_bytes()
        assert digest(data)==r["sha256"]
        shots[r["image"]]=uri(data)
    cases=trials(raw,previous(PUBLIC/"compare-new.jsonl"))
    for t in cases:
        t.update(group="people",id=t["image"],ok=max(t["new"][:1],default=0)>=.5,
                 prev=max(t["old"][:1],default=0)>=.5)
    for r,a in zip(previous(D/"rows.jsonl"),previous(OUT/"baseline.jsonl"),strict=True):
        assert r["code"]==a["code"] and digest(a["text"].encode())==r["digest"]
        frames,times,_,sha=load(r)
        assert sha==r["sha"]
        key=r.get("route",r["method"])
        value=r.get("final",r["vote"])
        if value<0:
            text=a["text"]
        elif key=="object":
            text=movement(r["sample"],a["q"])["text"]
        else:
            text=response(value,key,decide(r["obs"]) if key=="target" else None)["text"]
        points=r.get("anchors",[])
        pick=[int(p[0]) for p in points] or [0,len(times)//2,len(times)-1]
        cases.append(dict(group=r["split"],id=r["code"],q=a["q"],target=r["target"],base=a["text"],reply=text,
                     ok=correct(r,value if value>=0 else r["base"]),prev=correct(r,r["base"]),route=key,
                     points=points,times=[times[i] for i in pick],images=[pic(frames[i]) for i in pick]))
    blob=json.dumps(dict(cases=cases,shots=shots),ensure_ascii=False).replace("<","\\u003c")
    page=Path(__file__).with_suffix(".html").read_text("utf8")
    REPORT.write_text(page.replace("/*ROWS*/null",blob),encoding="utf8")
    print(REPORT,len(cases))


if __name__=="__main__":
    build()
