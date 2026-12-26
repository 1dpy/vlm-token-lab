"""Post-hoc spatial accounting for experiment 11. No model or evaluation changes."""
import argparse
import json
from pathlib import Path

import numpy as np

from .fusion_results import audit,load,read,require


def coefficients(links,area):
    """Row sums for input coefficients in the convex-mixing operation, weighted by box share."""
    groups={}
    require(np.all(np.isfinite(area)) and np.all(area>=0) and np.isclose(sum(area),1),"Box fractions")
    for src,dst,w in links:
        groups[dst]=groups.get(dst,0.)+w
    reached=sum(float(area[s]) for s,d,w in links)
    incoming=sum(float(area[s])*.25*w/groups[d] for s,d,w in links)
    displaced=.25*sum(float(area[d]) for d in groups)
    return dict(reached=reached,incoming=incoming,displaced=displaced)


def project(row,area):
    area=area/area.sum()
    return dict(qid=row["qid"],kept=float(area[row["kept"]].sum()),
                **{k:coefficients(row[k],area) for k in ("strict","expanded")})


def local(phase,pairs):
    from .diagnostics import overlap
    from .fusion_data import FOLDER
    from .gqa import ROOT
    folder=FOLDER if phase=="hold" else ROOT
    data={p["image"]:p for p in read(folder/"pairs.json")}
    rows=[]
    for p in pairs:
        for r,q in zip(p["rows"],data[p["image"]]["items"],strict=True):
            require(r["qid"]==q["qid"],"Input mismatch")
            rows.append(project(r,overlap(q["box"],*p["size"])))
    return rows


def summarize(rows,pairs):
    expected=[r["qid"] for p in pairs for r in p["rows"]]
    require([r["qid"] for r in rows]==expected,"Geometry alignment")
    mean=lambda v:100*float(np.mean(v))
    stats=dict(n=len(rows),kept=mean([r["kept"] for r in rows]))
    for method in ("strict","expanded"):
        values=[r[method] for r in rows]
        for r,v in zip(rows,values):
            a,b,c=v["incoming"],v["reached"],v["displaced"]
            require(0<=a<=.25*b+1e-10 and b>=0 and 0<=c<=.25*r["kept"]+1e-10
                    and 0<=r["kept"]<=1+1e-10 and r["kept"]+b<=1+1e-10,"Coefficient bounds")
        stats[method]={k:mean([v[k] for v in values]) for k in ("reached","incoming","displaced")}
        stats[method]["affected"]=sum(v["reached"]>1e-10 for v in values)
    return stats


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("dev","hold"))
    p.add_argument("--local",action="store_true",help="Validate using local GQA boxes")
    p.add_argument("--pack",action="store_true")
    args=p.parse_args()
    folder=Path("examples/fusion")/args.phase
    pairs=load(folder)
    audit(read(folder/"design.json"),pairs)
    path=folder/"geometry.json"
    rows=local(args.phase,pairs) if args.local else read(path)["rows"]
    stats=summarize(rows,pairs)
    if args.pack:
        require(args.local,"Cannot export without recomputing locally")
        path.write_text(json.dumps(dict(summary=stats,rows=rows),indent=2)+"\n",encoding="utf8")
    require(read(path)==dict(summary=stats,rows=rows),"Geometry archive mismatch")
    print(json.dumps(stats,indent=2))
