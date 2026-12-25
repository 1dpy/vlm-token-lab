"""Local-only GQA inspection page. Do not publish the generated dataset images."""
import argparse
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from .detail_results import audit,load,read,require,summarize
from .detail_data import FOLDER
from .gqa import ROOT
from .diagnostics import overlap


def thumbnail(path,src,expected):
    require(hashlib.sha256(path.read_bytes()).hexdigest()==src["sha256"],"Image checksum")
    with Image.open(path) as im:
        require(list(im.size)==expected,"Geometry")
        w,h=im.size
        side=max(w,h)
        left,top=(side-w)//2,(side-h)//2
        square=Image.new("RGB",(side,side),(122,116,104))
        square.paste(im,(left,top))
    square.thumbnail((640,640))
    buf=BytesIO()
    square.save(buf,"JPEG",quality=90,optimize=True)
    return "data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")


def collect(phase,folder):
    design=read(folder/"design.json")
    pairs=load(folder)
    audit(design,pairs,Path("examples/detail/head.json"))
    summary=summarize(pairs)
    require(phase==design["phase"],"Mismatched split")
    root=ROOT if phase=="dev" else FOLDER
    inputs={p["image"]:p for p in read(root/("pairs.json" if phase=="dev" else "hold.json"))}
    images=[]
    rows=[]
    for i,(p,src) in enumerate(zip(pairs,design["inputs"],strict=True)):
        inputs_pair=inputs[p["image"]]
        require(inputs_pair["split"]==phase,"Mismatched local input")
        w,h=p["size"]
        size=max(w,h)
        images.append(thumbnail(root/(p["image"]+".jpg"),src,p["size"]))
        for r,q in zip(p["rows"],inputs_pair["items"],strict=True):
            require(r["qid"]==q["qid"],"Local question mismatch")
            ax,ay,bw,bh=q["box"]
            box=[(ax*w+(size-w)//2)/size,(ay*h+(size-h)//2)/size,bw*w/size,bh*h/size]
            a=overlap(q["box"],w,h)
            methods={}
            for key,v in r["modes"].items():
                kept=v["kept"] if key!="full" else list(range(576))
                require(abs(v["coverage"]-a[kept].sum()/a.sum())<1e-7,"Coverage mismatch")
                methods[key]={k:v[k] for k in ("kept","correct","coverage","prediction","blank","reserved")}
                methods[key]["fused"]=len(v["links"])
            rows.append(dict(i=i,source=p["image"],qid=r["qid"],small=r["small"],k=r["k"],
                             question=q["question"],expected=q["answer"],box=box,
                             area=bw*bh,modes=methods))
    return dict(images=images,rows=rows,stats=summary)


def build(out,dev_only=False):
    payload={phase:collect(phase,Path("examples/detail")/phase)
             for phase in (("dev",) if dev_only else ("hold","dev"))}
    raw=json.dumps(payload,separators=(",",":"),ensure_ascii=True).replace("<",r"\u003c")
    page=Path(__file__).with_name("detail_report.html").read_text(encoding="utf8")
    require(page.count("/*ARCHIVE*/null")==1,"Bad template")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(page.replace("/*ARCHIVE*/null",raw),encoding="utf8")
    print(out,out.stat().st_size)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-only",action="store_true")
    parser.add_argument("--out",type=Path,default=Path("runs/10 小目标保护与对照实验.html"))
    args=parser.parse_args()
    build(args.out,args.dev_only)
