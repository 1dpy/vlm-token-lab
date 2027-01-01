"""Measure explicit photo match checks, preserving each completed query."""
import hashlib
import json
from pathlib import Path
import time

from .library import query_text
from .library_abstain_data import MANIFEST, ROOT, attach, gallery
from .library_expand_eval import save
from .library_match import verify
from .library_rerank import check_photos, eligible, qwen_engine
from .library_rerank_eval import position

CASES=ROOT/"cases"


def signature():
    h=hashlib.sha256(MANIFEST.read_bytes())
    for name in ("library_abstain_eval","library_abstain_data","library_match","library_rerank","library_photos"):
        h.update(Path(__file__).with_name(name+".py").read_text(encoding="utf8").encode())
    return h.hexdigest()


def timed(fn):
    import torch
    torch.cuda.synchronize()
    start=time.perf_counter()
    out=fn()
    torch.cuda.synchronize()
    return out,round((time.perf_counter()-start)*1000,3)


def measure(lib,case):
    import torch
    q=query_text(case["q"])
    target=case["target"]
    torch.cuda.reset_peak_memory_stats()
    result,fast=timed(lambda:lib.search(case["q"],"album","",0))
    rows=result["items"]
    assert len(rows)<=8
    # Reuse the same text embeddings. Only the preset and resulting shortlist differ.
    strict=lib.search(case["q"],"album","",0,mode="strict")["items"]
    old_skip=eligible(rows,q)
    (ordered,meta),ms=timed(lambda:verify(lib,rows,q))
    assert sorted(r["id"] for r in rows)==sorted(r["id"] for r in ordered)
    scores=[]
    repeat=None
    if rows:
        assert meta["used"]==min(len(rows),4) and not meta["cache"] and not meta["reason"]
        scores=next(reversed(lib.reranker.memo.values()))
        (again,second),repeat=timed(lambda:verify(lib,rows,q))
        assert again==ordered and second["cache"] and second["weak"]==meta["weak"]
        # The prior four-photo sort either skips or can use the very same logits.
        old,m=lib.reranker.apply(rows,q,"qwen")
        assert old==ordered and (m["cache"] or m["reason"]==old_skip)
    else:
        assert not meta["weak"] and not meta["used"]
    record=dict(size=len(rows),initial=position(rows,target),rank=position(ordered,target),
                strict_size=len(strict),strict_rank=position(strict,target),old_skip=old_skip,
                weak=meta["weak"],scores=scores,similarities=[x["similarity"] for x in rows],
                first=rows.index(ordered[0]) if rows else None,fast_ms=fast,check_ms=ms,
                repeat_ms=repeat,peak=round(torch.cuda.max_memory_allocated()/2**20,1))
    return record,[r["name"] for r in rows]


def main():
    cfg=gallery()
    manifest=json.loads(MANIFEST.read_bytes())
    assert manifest["gallery"]=={k:v for k,v in cfg.items() if k!="names"}
    cases=manifest["cases"]
    assert len(cases)==len({query_text(c["q"]) for c in cases})==128
    assert [c["target"] for c in cases]==cfg["names"][:64]+[""]*64
    assert [c["group"] for c in cases]==["positive"]*64+["near"]*48+["absent"]*16
    CASES.mkdir(exist_ok=True)
    sig=signature()
    records={}
    for p in CASES.glob("*.json"):
        row=json.loads(p.read_bytes())
        assert row["sig"]==sig and p.name==f"{row['i']:03}.json" and 0<=row["i"]<128
        records[row["i"]]=row
    if len(records)<128:
        import torch
        from PIL import Image
        from .studio import Studio
        lib=Studio().library
        attach(lib,cfg)
        start=time.perf_counter()
        lib.encoder()
        chat,reason=qwen_engine(lib.app)
        if reason:
            raise RuntimeError(reason)
        check_photos(chat,[Image.new("RGB",(336,336),"gray")]*4,"一张灰色的画面")
        torch.cuda.synchronize()
        print("Warmup (s)",round(time.perf_counter()-start,3),"resume",len(records),flush=True)
        # Alternate negative and positive queries so thermal drift is shared.
        for j in range(128):
            i=j//2+64*(j%2)
            if i in records:
                continue
            row,names=measure(lib,cases[i])
            records[i]=dict(sig=sig,names=names,i=i,**row)
            save(CASES/f"{i:03}.json",records[i])
            if len(records)%16==0:
                print("saved",len(records),flush=True)
    public=[{k:v for k,v in records[i].items() if k not in ("names","sig")} for i in range(128)]
    (ROOT/"results.jsonl").write_bytes(b"".join((json.dumps(row)+"\n").encode() for row in public))
    print("Complete",len(public),flush=True)


if __name__=="__main__":
    main()
