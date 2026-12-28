"""Construct noun-matched GQA queries before any inference. One group per photo."""
from collections import defaultdict
from pathlib import Path
import hashlib
from .group_study import ROOT, read, rect
from .grounding import NAMES, COLORS
from .attribute_words import HUMAN, WEAR, ACT, HELD

DEST=ROOT/"attribute"
OUT=Path("runs/attribute")
EXTRA=ROOT/"attribute-confirm"
COL={v:k+"色" for k,v in COLORS.items()}
NAME={v:k for k,v in reversed(list(NAMES.items()))}
OBJECTS=set("car bus truck train boat bike motorcycle bicycle airplane shirt hat umbrella bottle cup bowl plate chair bag suitcase flower kite book surfboard jacket pants shoe sign fruit apple dress helmet pillow vase ball balloon shorts building glass towel blanket flag skateboard".split())
COUNTS={"cloth":32,"action":32,"color":32}


def cues(s,obj,group):
    colors=sorted(set(obj["attributes"]) & COL.keys())
    if group=="color":
        return [COL[c] for c in colors]
    found=[]
    for rel in obj["relations"]:
        other=s["objects"][rel["object"]]
        noun=other["name"]
        if group=="cloth" and rel["name"]=="wearing" and noun in WEAR:
            verb="戴" if noun in ("cap","hat","helmet") else "系" if noun=="tie" else "穿"
            found.extend(verb+COL[c]+WEAR[noun] for c in sorted(set(other["attributes"]) & COL.keys()))
        if group=="action" and rel["name"] in ("holding","riding","carrying") and noun in HELD:
            verb={"holding":"拿着","riding":"骑着","carrying":"提着"}[rel["name"]]
            found.append(verb+HELD[noun])
    return found+([ACT[x] for x in obj["attributes"] if x in ACT] if group=="action" else [])


def options(s,group):
    objs=defaultdict(list)
    for obj in s["objects"].values():
        noun=obj["name"]
        if (group=="color" and noun in OBJECTS and noun in NAME) or (group!="color" and noun in HUMAN):
            objs[noun].append(obj)
    for noun,grouped in sorted(objs.items()):
        if not 2<=len(grouped)<=6:
            continue
        hints=[cues(s,obj,group) for obj in grouped]
        valid=[]
        for i,obj in enumerate(grouped):
            b=rect(s,obj)
            if (b[2]-b[0])*(b[3]-b[1])<.001:
                continue
            unique=next((h for h in hints[i] if sum(h in t for t in hints)==1),None)
            if unique:
                valid.append(dict(cue=unique,ref=b))
        if valid and (group=="action" or len(valid)>=2):
            yield dict(noun=noun,word=(NAME if group=="color" else HUMAN)[noun],items=valid[:2])


def cases():
    seen={r["image"] for k in ("pairs","detail/fit","detail/hold","fusion/pairs","refine/pairs","instances/queries")
          for r in read(ROOT/(k+".json"))}
    assert len(seen)==536
    g=read(ROOT/"val_sceneGraphs.json")
    keys=sorted(g,key=lambda x:hashlib.sha256(("attributes-v1"+x).encode()).digest())
    rows=[]
    used=set()
    for split in ("dev","hold"):
        for group in COUNTS:
            n=6 if split=="dev" else COUNTS[group]
            selected=[]
            for key in keys:
                if key in used or (key in seen)!=(split=="dev"):
                    continue
                pair=next(options(g[key],group),None)
                if not pair:
                    continue
                used.add(key)
                selected.append(dict(image=key,group=group,split=split,**pair))
                if len(selected)==n:
                    break
            if split=="hold" and len(selected)!=n:
                raise RuntimeError((group,len(selected)))
            rows+=selected
    return rows


def fetch():
    from .group_hold import fetch
    fetch(cases(),DEST)


def additional():
    """A fresh fixed 48-photo split after the original 96 informed routing."""
    from .group_hold import fetch
    seen={r["image"] for k in ("pairs","detail/fit","detail/hold","fusion/pairs","refine/pairs",
                               "instances/queries","attribute/queries") for r in read(ROOT/(k+".json"))}
    assert len(seen)==632
    graph=read(ROOT/"val_sceneGraphs.json")
    keys=sorted(set(graph)-seen,key=lambda x:hashlib.sha256(("confirm-v1"+x).encode()).digest())
    rows=[]
    for group in COUNTS:
        n=0
        for key in keys:
            if key in seen:
                continue
            item=next(options(graph[key],group),None)
            if item:
                rows.append(dict(image=key,group=group,split="confirm",**item))
                seen.add(key)
                n+=1
                if n==16:
                    break
        assert n==16
    fetch(rows,EXTRA)


if __name__=="__main__":
    import sys
    additional() if "--confirm" in sys.argv else fetch()
