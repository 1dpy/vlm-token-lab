"""Default offline report includes numeric records only. --local is for the data owner."""
from pathlib import Path
from io import BytesIO
import argparse
import base64
import json
from PIL import Image
import numpy as np
from .r30_results import PUBLIC,load,lines,verify
from .r30_audit import records,describe,frames
from .revision import REVISION


def thumbnail(x):
    image=Image.fromarray(x)
    image.thumbnail((208,132))
    buf=BytesIO()
    image.save(buf,"JPEG",quality=77)
    return "data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")


def main(local=False):
    data=dict(summary=verify(),pairs=[],diagnostic=load(PUBLIC/"diagnostic.json")["confirm"])
    meta=load(PUBLIC/"confirm_inputs.json")
    private=records()["confirm"] if local else None
    for i,(entry,row,qa) in enumerate(zip(meta["rows"],lines(PUBLIC/"confirm.jsonl"),
                                          load(PUBLIC/"quality.json"),strict=True)):
        inside=bool(qa[1]) and not any(s[0] in meta["adjustments"] for s in entry["sources"])
        r=dict(index=i+1,group=entry["group"],labels=entry["labels"],topic=entry["topic"],inside=inside,
               centers=entry["centers"],changed=row["sides"][0][0]["positions"]!=row["sides"][1][0]["positions"],
               gray=row["gray"]["scores"],sides=[[z["scores"] for z in v] for v in row["sides"]])
        if local:
            q=private[i]
            x,src=frames(q)
            if describe(q,x,src)!=entry:
                raise ValueError("Source does not match archive")
            r.update(question=q["question"],options=q["options"],images=[[thumbnail(v) for v in side] for side in x])
        data["pairs"].append(r)
    path=Path("runs")/("30 本机画面与问题.html" if local else "30 视觉反事实配对.html")
    path.parent.mkdir(parents=True,exist_ok=True)
    text=Path(__file__).with_suffix(".html").read_text("utf8").replace("__REVISION__",REVISION)
    path.write_text(text.replace("/*DATA*/null",json.dumps(data,allow_nan=False,ensure_ascii=False,
                    separators=(",",":")).replace("<","\\u003c")),"utf8")
    print(path)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--local",action="store_true")
    main(p.parse_args().local)
