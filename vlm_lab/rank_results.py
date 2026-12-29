"""Recompute the action ranking study from public geometric observations."""
import json
import hashlib
from pathlib import Path
import numpy as np
from .person_compare import earlier
from .person_results import encode,order,previous,collect,OUT,paired
from .person import weights
from .action_rank import features,rank,train
from .grounding import iou

PUBLIC=Path("examples/rank")


def trials(rows,pairs=None):
    by={r["image"]:r for r in rows}
    scores={(r["image"],r["index"]):r for r in (pairs or [])}
    output=[]
    for t in encode(rows):
        row=by[t["image"]]
        item=row["items"][t["index"]]
        ids=order(t,weights())
        new,boxes=rank(item["old"],row["people"],item["detail"],t["activity"],ids[0] if ids else 0,t["nested"])
        check=scores.get((t["image"],t["index"]))
        if pairs is not None:
            assert (check is not None)==(len(ids)>1)
        if check:
            assert check["ids"]==ids[:2]
            assert len(check["scores"])==2 and np.isfinite(check["scores"]).all()
        swapped=bool(check and min(check["scores"])>0)
        prev=[float(t["y"][k]) for k in ids]
        after=[iou(b,t["ref"]) for b in boxes]
        reranked=[float(t["y"][k]) for k in new]
        plain=ids[:1]
        scores_before=t["x"]@weights()
        for k in t["nested"]:
            scores_before[k]-=1.
        for k in np.argsort(-scores_before,kind="stable"):
            if len(plain)==3:
                break
            if all(iou(t["boxes"][j],t["boxes"][k])<.4 for j in plain):
                plain.append(int(k))
        output.append(dict(image=t["image"],index=t["index"],q=t["query"],ref=t["ref"],
                           before=[t["boxes"][k] for k in ids],boxes=boxes,old=prev,new=after,sort=reranked,
                           plain=[float(t["y"][k]) for k in plain],
                           swap=swapped,pair=check["scores"] if check else [],ids=ids,order=new,
                           direct=float(t["y"][0]) if t["old"] else 0.,
                           possible=bool(len(t["y"]) and t["y"].max()>=.5)))
    return output


def stats(rows):
    def result(v):
        return paired([dict(image=r["image"],possible=r["possible"],baseline=bool(r["old"] and r["old"][0]>=.5),
                            hit=v(r)>=.5,changed=False) for r in rows])
    primary=result(lambda r:next(iter(r["new"]),0.))
    primary.pop("changed")
    primary.pop("oracle")
    summary=dict(**primary,single=sum(r["direct"]>=.5 for r in rows),before_total=sum(len(r["old"]) for r in rows),
                 after_total=sum(len(r["new"]) for r in rows),compared=sum(bool(r["pair"]) for r in rows),
                 swapped=sum(r["swap"] for r in rows),upper=sum(r["possible"] for r in rows))
    for label in ("old","new"):
        values=[x[label][0] if x[label] else 0. for x in rows]
        summary[label+"_iou"]=round(float(np.mean(values)),5)
        summary[label+"_75"]=sum(v>=.75 for v in values)
    pair=result(lambda r:r["old"][int(r["swap"])] if r["old"] else 0.)
    summary["pair"]={k:pair[k] for k in ("hits","gain","loss")}
    def hit(r,key,count):
        return max(r[key][:count],default=0.)>=.5
    for k in ("old","sort","new"):
        summary[k]={}
        for name,n in (("two",2),("matched",None),("expanded",3)):
            if k=="old" and name=="expanded":
                continue
            slots=lambda r:min(len(r["old"]),len(r["new"])) if n is None else n
            summary[k][name]=sum(hit(r,k,slots(r)) for r in rows)
    summary["matched_total"]=sum(min(len(r["old"]),len(r["new"])) for r in rows)
    summary["old_displayed"]=sum(max(r["old"],default=0.)>=.5 for r in rows)
    def contrast(old,new,n):
        seq=[]
        for r in rows:
            limit=min(len(r[old]),len(r[new]),n)
            seq.append(dict(image=r["image"],baseline=hit(r,old,limit),hit=hit(r,new,limit),
                            possible=True,changed=False))
        s=paired(seq)
        return dict(slots=sum(min(len(r[old]),len(r[new]),n) for r in rows),
                    **{k:s[k] for k in ("baseline","hits","gain","loss","pp","ci")})
    summary["matched"]=contrast("old","new",3)
    summary["top2"]=contrast("plain","new",2)
    summary["top3"]=contrast("plain","new",3)
    summary["sort_only"]=contrast("plain","sort",3)
    summary["reordered"]=sum(r["ids"][1:]!=r["order"][1:len(r["ids"])] for r in rows if len(r["ids"])>=2)
    return summary


def validation(rows):
    by={r["image"]:r for r in rows}
    data=encode(rows)
    for t in data:
        row=by[t["image"]]
        item=row["items"][t["index"]]
        _,t["features"]=features(item["old"],row["people"],item["detail"],t["activity"])
        t["fold"]=int(hashlib.sha256(("rank22"+t["image"]).encode()).hexdigest(),16)%5
    ws=[train([t for t in data if t["fold"]!=f]) for f in range(5)]
    return sum(int(t["y"][(t["features"]@ws[t["fold"]]).argmax()]>=.5) for t in data if len(t["y"]))


def audit(dev,test,old,new):
    assert len(dev)==198 and len(test)==128 and all(r["split"]=="fresh" for r in test)
    for key in ("image","sha256"):
        assert len({r[key] for r in dev+test})==326
    a,b=trials(dev,old),trials(test,new)
    assert len(a)==223 and len(b)==152
    return dict(dev=stats(a),cv=validation(dev),test=stats(b),multiple=stats([r for r in b if len(r["ids"])>=2]))


if __name__=="__main__":
    import sys
    write="--build" in sys.argv
    dev=earlier()
    names=("fresh.jsonl","compare-old.jsonl","compare-new.jsonl")
    if write:
        data=[collect("fresh"),previous(OUT/names[1]),previous(OUT/names[2])]
    else:
        data=[previous(PUBLIC/name) for name in names]
    result=audit(dev,*data)
    if write:
        PUBLIC.mkdir(exist_ok=True,parents=True)
        for name,group in zip(names,data):
            (PUBLIC/name).write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in group),encoding="utf8")
        (PUBLIC/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    assert result==json.loads((PUBLIC/"summary.json").read_bytes())
    print(result)
