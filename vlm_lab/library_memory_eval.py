"""Frozen paired search benchmark. Timings exclude initial model loads and rendering."""
from hashlib import sha256
import json
from pathlib import Path
import time

from .library import query_text
from .library_abstain_eval import timed
from .library_expand_eval import save
from .library_match import verify
from .library_memory import describe
from .library_memory_data import TOPICS,MANIFEST,ROOT,attach
from .library_rerank import check_photos,qwen_engine
from .library_rerank_data import summary
from .library_rerank_eval import position

GROUPS=("spoken",)*3+("vague",)*3+("mistaken",)*3+("precise",)*3+("near",)*5+("absent",)
CASES=ROOT/"measured"


def signature():
    h=sha256(MANIFEST.read_bytes())
    for name in ("library_memory","library_memory_data","library_memory_eval","library_http",
                 "library_match","library_rerank","library_photos"):
        h.update(Path(__file__).with_name(name+".py").read_text(encoding="utf8").encode())
    return h.hexdigest()


def validate():
    groups=json.loads((ROOT/"gallery.json").read_bytes())
    manifest=json.loads(MANIFEST.read_bytes())
    assert summary(groups)==manifest["gallery"]
    cases=manifest["cases"]
    assert len(cases)==len({query_text(c["q"]) for c in cases})==144
    for i,c in enumerate(cases):
        k,j=divmod(i,18)
        assert c["topic"]==TOPICS[k] and c["group"]==GROUPS[j]
        assert c["target"]==(groups[TOPICS[k]]["names"][j] if j<12 else "")
        assert bool(c.get("detail"))==(c["group"]=="vague")
    return groups,cases


def measure(lib,case,use_memory,more=False):
    import torch
    q=case["q"]
    detail=case["detail"] if more else ""
    if not use_memory and detail:
        q+="，"+detail
        detail=""
    # Compare new text inputs without replaying any cached query or score.
    lib.queries.clear()
    lib.reranker.memo.clear()
    torch.cuda.reset_peak_memory_stats()
    out,ms=timed(lambda:lib.search(q,"album","",0,recall=use_memory,detail=detail))
    rows=out["items"]
    assert len(rows)==out["total"]<=8
    (ordered,m),cost=timed(lambda:verify(lib,rows,out["needle"]))
    assert len(rows)==len(ordered) and not m["cache"]
    assert not rows or (not m["reason"] and m["used"]==min(4,len(rows)))
    assert sorted(r["id"] for r in rows)==sorted(r["id"] for r in ordered)
    logits=next(reversed(lib.reranker.memo.values())) if rows else []
    rec=dict(size=len(rows),initial=position(rows,case["target"]),
             rank=position(ordered,case["target"]),weak=m["weak"],
             sims=[r["similarity"] for r in rows],scores=logits,
             ms=ms,extra_ms=cost if rows else 0.,
             peak=round(torch.cuda.max_memory_allocated()/2**20,1))
    return rec,[r["name"] for r in rows]


def pair(lib,i,c,more):
    suffix="_detail" if more else ""
    detail=c["detail"] if more else ""
    plain=query_text(c["q"]+("，"+detail if more else ""))
    hints=describe(c["q"],detail)
    same=plain==hints.main and not hints.optional
    values,names={},{}
    for use in ([False] if same else ([True,False] if i%2 else [False,True])):
        key=("memory" if use else "original")+suffix
        values[key],names[key]=measure(lib,c,use,more)
    if same:
        values["memory"+suffix]=values["original"+suffix]
        names["memory"+suffix]=names["original"+suffix]
    return values,names


def main():
    groups,cases=validate()
    sig=signature()
    CASES.mkdir(exist_ok=True)
    records={}
    for path in CASES.glob("*.json"):
        r=json.loads(path.read_bytes())
        assert r["sig"]==sig and 0<=r["i"]<len(cases) and path.name==f"{r['i']:03}.json"
        records[r["i"]]=r
    if len(records)<len(cases):
        from .studio import Studio
        from PIL import Image
        import torch
        lib=Studio().library
        attach(lib,groups)
        then=time.perf_counter()
        lib.encoder()
        chat,reason=qwen_engine(lib.app)
        if reason:
            raise RuntimeError(reason)
        check_photos(chat,[Image.new("RGB",(336,336),"gray")]*4,"一张灰色的画面")
        torch.cuda.synchronize()
        print("warmup",round(time.perf_counter()-then,3),"resume",len(records),flush=True)
        for i,c in enumerate(cases):
            if i in records:
                continue
            values,names=pair(lib,i,c,False)
            if c.get("detail"):
                extra,paths=pair(lib,i,c,True)
                values.update(extra)
                names.update(paths)
            row=dict(i=i,sig=sig,names=names,**values)
            save(CASES/f"{i:03}.json",row)
            records[i]=row
            if len(records)%12==0:
                print("saved",len(records),flush=True)
    public=[{k:v for k,v in records[i].items() if k not in ("names","sig")} for i in range(len(cases))]
    (ROOT/"results.jsonl").write_bytes(b"".join((json.dumps(r)+"\n").encode() for r in public))
    print("complete",len(public))


if __name__=="__main__":
    main()
