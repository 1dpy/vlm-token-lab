"""One additional detector view per unique user-specified zone. No access to precise boxes."""
from pathlib import Path
import json

from .group_results import load,ROOT
from .grounding import Grounder, ZONES,target,iou
from .instances import resolve,area
from .moment_results import compare
from .group_hold import DEST
from .studio_io import decode_image
from .zoom import proposals,zone_result,needs_zone

CACHE=Path("runs/attribute/zones.jsonl")
PUBLIC=Path("examples/attribute/zones.jsonl")


def tasks():
    for r in load(ROOT/"hold.jsonl"):
        for i,b in enumerate(r["references"]):
            x,y=(max(0,min(2,int(1.5*(b[j]+b[j+2])))) for j in (0,1))
            req=target(ZONES[y*3+x]+"的"+r["query"]+"在哪里？")
            yield r,i,req


def infer():
    import torch
    torch.set_num_threads(4)
    CACHE.parent.mkdir(exist_ok=True,parents=True)
    processed={(r["image"],tuple(r["zone"])) for r in load(CACHE)} if CACHE.exists() else set()
    tiny=Grounder()
    with CACHE.open("a",encoding="utf8") as out:
        for r,i,req in tasks():
            key=r["image"],req.zone
            if key in processed:
                continue
            full=resolve(r["tiny"],r["base"],req)
            if not needs_zone(full,req.zone):
                continue
            im=decode_image((DEST/(key[0]+".jpg")).read_bytes())
            views=proposals(tiny,im,req,r["tiny"],req.zone)["views"]
            processed.add(key)
            print(json.dumps(dict(image=key[0],zone=key[1],views=views)),file=out,flush=True)
            if len(processed)%10==0:
                print("zoom",len(processed),flush=True)
    print("zoom",len(processed),flush=True)


def evaluate(rows):
    from collections import defaultdict
    keys={(row["image"],tuple(row["zone"])):row["views"] for row in rows}
    used=set()
    results=[]
    for r,i,req in tasks():
        key=r["image"],req.zone
        old=resolve(r["tiny"],r["base"],req)
        flag=needs_zone(old,req.zone)
        if flag:
            used.add(key)
        new=zone_result(r["tiny"],r["base"],req,keys[key]) if flag else old
        ref=r["references"][i]
        a,b=[int(bool(s) and iou(s[0]["box"],ref)>=.5) for s in (old,new)]
        results.append((r["image"],area(ref)<.02,flag,a,b))
    assert len(used)==len(keys)==len(rows) and len(results)==235
    stats={"calls":len(used)}
    for k in ("all","small","large"):
        group=[v for v in results if k=="all" or (k=="small")==v[1]]
        d=defaultdict(list)
        for image,_,_,a,b in group:
            d[image].append(b-a)
        stats[k]=dict(n=len(group),requested=sum(t[2] for t in group),old=sum(t[3] for t in group),
                      new=sum(t[4] for t in group),gain=sum(t[4]>t[3] for t in group),
                      loss=sum(t[4]<t[3] for t in group),
                      delta=compare([(sum(s),len(s)) for s in d.values()]))
    assert stats["all"]["old"]==125
    return stats


if __name__=="__main__":
    import sys
    if "--infer" in sys.argv:
        infer()
    elif "--build" in sys.argv:
        stats=evaluate(load(CACHE))
        PUBLIC.parent.mkdir(exist_ok=True,parents=True)
        PUBLIC.write_bytes(CACHE.read_bytes().replace(b"\r\n",b"\n"))
        PUBLIC.with_suffix(".json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
        print(stats)
    else:
        stats=evaluate(load(PUBLIC))
        assert stats==json.loads(PUBLIC.with_suffix(".json").read_bytes())
        print(stats)
