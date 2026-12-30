"""Offline chart and per-item flips. No raw prompts or media."""
import json
from pathlib import Path
from .revision import REVISION
from .r29_results import PUBLIC,verify,lines,load


def main():
    summary=verify()
    data=dict(summary=summary,rows=[])
    m=load(PUBLIC/"plan.json")["inputs"]
    known={q[0] for k in ("fit","dev") for r in m[k] for q in r[3]}
    for i,r in enumerate(lines(PUBLIC/"video.jsonl")):
        for a,t in zip(r["answers"],m["test"][i][3],strict=True):
            data["rows"].append(dict(clip=i+1,qid=a["qid"],label=a["label"],area=t[3],
                unseen=t[0] not in known,scores=a["scores"],turns=a["turns"],sha=r["sha"][:12]))
    template=Path(__file__).with_suffix(".html").read_text("utf8")
    path=Path("runs/29 回答正确性与证据归因.html")
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(template.replace("__COMMIT__",REVISION).replace("/*DATA*/null",json.dumps(data,allow_nan=False,
                    separators=(",",":")).replace("<","\\u003c")),"utf8")
    print(path)


if __name__=="__main__":
    main()
