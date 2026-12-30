"""Build a local paired review with numbers only, no media or question text."""
from pathlib import Path
import json
from .r27_results import PUBLIC,load,lines,compute


def main():
    fit=load(PUBLIC/"fit.json")
    plan=load(PUBLIC/"plan.json")
    v=lines(PUBLIC/"videos.jsonl")
    p=lines(PUBLIC/"images.jsonl")
    s=compute(fit,plan,v,p,load(PUBLIC/"times.json"))
    if s!=load(PUBLIC/"summary.json"):
        raise ValueError("Rebuild and verify the summary first")
    obj=dict(summary=s,training=fit["curve"],chosen=fit["chosen"],cut=fit["threshold"])
    for mode,data in [("video",v),("images",p)]:
        rows=[]
        for j,r in enumerate(data):
            for a in r["answers"]:
                if mode=="video":
                    pred={k:max(range(3),key=values.__getitem__) for k,values in a["scores"].items()}
                    for k in ("drop","learned"):
                        pred[k+"_dynamic"]=pred[k+str(a["budget"])]
                    hits={k:int(i==a["label"]) for k,i in pred.items()}
                else:
                    pred={k:val[:8] for k,val in a["output"].items()}
                    hits=a["correct"]
                rows.append(dict(source=j+1,q=a["qid"],key=r["sha"][:10],hit=hits,pred=pred,
                                 gate=a["gate"],budget=a.get("budget",a.get("k")),
                                 entropy=a.get("entropy"),answer=a.get("label")))
        obj[mode]=rows
    path=Path("runs/27 学习融合与动态预算.html")
    path.parent.mkdir(exist_ok=True,parents=True)
    body=Path(__file__).with_suffix(".html").read_text("utf8")
    path.write_text(body.replace("/*JSON*/null",json.dumps(obj,separators=(",",":"),allow_nan=False)),"utf8")
    print(path)


if __name__=="__main__":
    main()
