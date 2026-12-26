"""Export a local, network-free inspection page for experiment 11."""
import argparse
import json
from pathlib import Path

from .detail_report import thumbnail
from .fusion_data import FOLDER
from .fusion_geometry import local,summarize as summarize_geometry
from .fusion_results import audit,load,read,require,summarize
from .gqa import ROOT


def collect(phase):
    folder=Path("examples/fusion")/phase
    design=read(folder/"design.json")
    records=load(folder)
    audit(design,records)
    stats=summarize(records)
    geometry=read(folder/"geometry.json")
    require(geometry["rows"]==local(phase,records) and
            summarize_geometry(geometry["rows"],records)==geometry["summary"],"Geometry mismatch")
    require(design["phase"]==phase and stats==read(folder/"summary.json"),"Unexpected split")
    root=ROOT if phase=="dev" else FOLDER
    inputs={p["image"]:p for p in read(root/"pairs.json")}
    images,rows=[],[]
    for i,(pair,meta) in enumerate(zip(records,design["inputs"],strict=True)):
        src=inputs[pair["image"]]
        images.append(thumbnail(root/(pair["image"]+".jpg"),meta,pair["size"]))
        for r,q in zip(pair["rows"],src["items"],strict=True):
            require(r["qid"]==q["qid"],"Question mismatch")
            rows.append(dict(**r,image=pair["image"],i=i,question=q["question"],expected=q["answer"]))
    return dict(images=images,rows=rows,stats=stats,geometry=geometry["summary"])


def build(out,dev_only=False):
    data={s:collect(s) for s in (("dev",) if dev_only else ("hold","dev"))}
    raw=json.dumps(data,ensure_ascii=True,separators=(",",":")).replace("<",r"\u003c")
    page=Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    require(page.count("/*DATA*/null")==1,"Template placeholder")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(page.replace("/*DATA*/null",raw),encoding="utf8")
    print(out,out.stat().st_size)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("runs/11 冗余信息融合与注意力补偿实验.html"))
    parser.add_argument("--dev-only",action="store_true")
    args=parser.parse_args()
    build(args.out,args.dev_only)
