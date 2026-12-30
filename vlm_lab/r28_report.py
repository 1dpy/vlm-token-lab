"""Offline per-question comparison of exact selected positions, without raw media."""
import json
from pathlib import Path
from .r28_results import PUBLIC,verify,lines,load
from .r27_results import PUBLIC as OLD


def main():
    data=dict(summary=verify(),candidate=load(PUBLIC/"plan.json")["selected"])
    for k in ("video","objects","development"):
        out=[]
        records=lines(PUBLIC/(k+".jsonl"))
        if k=="development":
            prior=lines(OLD/"videos.jsonl")
        for i,r in enumerate(records):
            for j,a in enumerate(r["answers"]):
                if k=="development":
                    src=prior[i]["answers"][j]
                    scores=a["scores"]|{m:src["scores"][m] for m in ("drop","legacy","full")}
                    scores["retain"]=scores["region"]
                    scores["early"]=scores["region_early"]
                    label=src["label"]
                else:
                    scores=a["scores"]
                    label=a["label"]
                predictions={m:max(range(3),key=values.__getitem__) for m,values in scores.items()}
                obj=dict(clip=i+1,q=a["qid"],label=label,p=predictions,sha=r["sha"][:10])
                if k!="development":
                    obj.update(old=a["old"],new=a["new"])
                out.append(obj)
        data[k]=out
    template=Path(__file__).with_suffix(".html").read_text("utf8")
    path=Path("runs/28 问题感知证据保留.html")
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(template.replace("/*DATA*/null",json.dumps(data,allow_nan=False,
                     separators=(",",":")).replace("<","\\u003c")),"utf8")
    print(path)


if __name__=="__main__":
    main()
