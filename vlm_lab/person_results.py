"""Replay person ranking from compact proposals. Use only the earlier 58 labels in fitting."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .attribute_results import ROOT
from .attribute_study import previous,prompt
from .attributes import description
from .grounding import iou
from .moment_results import compare
from .person import choices,shortlist,protect_whole
from .person_study import OUT,PUBLIC,groups


def collect(extra,partial=False):
    if extra:
        folder=OUT/extra if extra in ("check","fresh") else OUT
        q={(t["image"],t["prompt"]):t["box"] for t in previous(folder/"qwen.jsonl")}
    else:
        q={(row["image"],prompt(row,i)):i["old"] for stem in ("records","confirm")
           for row in previous(ROOT/(stem+".jsonl")) if row["group"]=="action" for i in row["items"]}
    seen=previous(OUT/(extra+".jsonl" if extra in ("check","fresh") else "test.jsonl" if extra else "dev.jsonl"))
    rows=[]
    for (row,_),view in zip(groups(extra),seen,strict=not partial):
        assert row["image"]==view["image"]
        items=[]
        for item,d in zip(row["items"],view["details"],strict=True):
            query=prompt(row,item)
            old=q[row["image"],query]
            items.append(dict(cue=item["cue"],ref=item["ref"],old=old,detail=d))
        bodies=[dict(p,points=[[0.,0.,0.]]*5+p["points"][5:]) for p in view["people"]]
        rows.append(dict(image=row["image"],word=row["word"],sha256=row["sha256"],split=row["split"],
                         items=items,people=bodies,device=view["device"]))
    return rows


def encode(rows):
    output=[]
    for r in rows:
        for j,item in enumerate(r["items"]):
            detail=item["detail"]
            desc=description(prompt(r,item))
            old=item["old"] or detail["local"]
            boxes,x=choices(old,r["people"],detail,desc.activity)
            nested=protect_whole(boxes,desc.activity,detail["objects"]) if old else []
            y=np.array([iou(item["ref"],b) for b in boxes])
            output.append(dict(image=r["image"],index=j,split=r["split"],boxes=boxes,x=x,y=y,nested=nested,
                               old=old,query=prompt(r,item),activity=desc.activity,ref=item["ref"]))
    return output


def paired(rows):
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["image"]].append(int(r["hit"])-int(r["baseline"]))
    delta=[a for v in grouped.values() for a in v]
    return dict(n=len(rows),images=len(grouped),baseline=sum(int(r["baseline"]) for r in rows),
                hits=sum(int(r["hit"]) for r in rows),oracle=sum(int(r["possible"]) for r in rows),
                changed=sum(int(r["changed"]) for r in rows),gain=delta.count(1),loss=delta.count(-1),
                **compare([(sum(s),len(s)) for s in grouped.values()]))


def outcomes(cases,chooser):
    for t in cases:
        boxes=t["boxes"]
        idx=chooser(t) if boxes else 0
        yield dict(image=t["image"],index=t["index"],baseline=bool(t["old"] and t["y"][0]>=.5),
                   hit=bool(boxes and t["y"][idx]>=.5),possible=bool(boxes and t["y"].max()>=.5),
                   changed=bool(boxes and (not t["old"] or idx!=0)),choice=idx)


def order(r,coef):
    return shortlist(r["boxes"],r["x"],coef,r["nested"],r["activity"] if r["old"] else None)


def audit(dev,test,check):
    from .person import select_index,fit
    assert len(dev)==54 and len(test)==80 and len(check)==64
    assert len({r["image"] for r in dev+test+check})==198
    assert len({r["sha256"] for r in dev+test+check})==198
    assert all(r["split"]=="new" for r in test)
    assert all(r["split"]=="check" for r in check)
    seen={r["image"] for f in ("records","confirm") for r in previous(ROOT/(f+".jsonl"))}
    assert not (seen & {r["image"] for r in test+check})
    a,b=encode(dev),encode(test)
    c=encode(check)
    assert len(a)==58 and len(b)==91 and len(c)==74
    coef=fit(a)
    def score(items):
        selected=paired(list(outcomes(items,lambda r:order(r,coef)[0])))
        selected["first_round"]=paired(list(outcomes(items,lambda r:shortlist(r["boxes"],r["x"],coef,r["nested"])[0])))
        selected["unguarded"]=sum(d["hit"] for d in outcomes(items,lambda r:select_index(r["x"],coef)))
        return selected
    groups={"historical":a,"revisit17":[r for r in a if r["split"]=="confirm"],"new":b,
            "check":c,
            "contact":[r for r in b if r["activity"].startswith(("holding","carrying","riding"))],
            "posture":[r for r in b if r["activity"] in ("standing","sitting","kneeling","walking","running")]}
    groups["check_contact"]=[r for r in c if r["activity"].startswith(("holding","carrying","riding"))]
    groups["check_posture"]=[r for r in c if r["activity"] in ("standing","sitting","kneeling","walking","running")]
    stats={k:score(v) for k,v in groups.items()}
    for name,v in groups.items():
        indices=[order(t,coef) for t in v]
        stats[name]["displayed_hits"]=sum(any(t["y"][k]>=.5 for k in ids) for t,ids in zip(v,indices,strict=True))
        stats[name]["multiple"]=sum(len(ids)>1 for ids in indices)
        stats[name]["boxes_shown"]=sum(map(len,indices))
    assert stats["revisit17"]["baseline"]==7
    return stats


if __name__=="__main__":
    import sys
    write="--build" in sys.argv
    names=("dev","test","check")
    rows=[collect(flag) if write else previous(PUBLIC/(key+".jsonl"))
          for key,flag in zip(names,(False,True,"check"))]
    stats=audit(*rows)
    if write:
        PUBLIC.mkdir(parents=True,exist_ok=True)
        for k,part in zip(names,rows):
            (PUBLIC/(k+".jsonl")).write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in part),encoding="utf8")
        (PUBLIC/"summary.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
    assert stats==json.loads((PUBLIC/"summary.json").read_bytes())
    print(stats)
