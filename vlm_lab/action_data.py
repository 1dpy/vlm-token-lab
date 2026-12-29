"""One disjoint action-only sample from the same GQA validation graphs."""
import hashlib
from .attribute_data import ROOT, options, read
from .group_hold import fetch

DEST=ROOT/"actions"
CHECK=ROOT/"actions-check"
FRESH=ROOT/"actions-rank"


def sample(check=False,fresh=False):
    used={r["image"] for k in ("pairs","detail/fit","detail/hold","fusion/pairs","refine/pairs",
                               "instances/queries","attribute/queries","attribute-confirm/queries")
          for r in read(ROOT/(k+".json"))}
    assert len(used)==680
    if check or fresh:
        used.update(r["image"] for r in read(DEST/"queries.json"))
        assert len(used)==760
    if fresh:
        used.update(r["image"] for r in read(CHECK/"queries.json"))
        assert len(used)==824
    count=128 if fresh else 64 if check else 80
    g=read(ROOT/"val_sceneGraphs.json")
    result=[]
    for key in sorted(set(g)-used,key=lambda x:hashlib.sha256(("action-test-1/"+x).encode()).digest()):
        entry=next(options(g[key],"action"),None)
        if entry:
            result.append(dict(image=key,split="fresh" if fresh else "check" if check else "new",group="action",**entry))
        if len(result)==count:
            break
    assert len(result)==count
    return result


if __name__=="__main__":
    import sys
    check="--check" in sys.argv
    fresh="--fresh" in sys.argv
    fetch(sample(check,fresh),FRESH if fresh else CHECK if check else DEST)
