"""Resumable, paired measurement of a second review batch. No changes to the live app."""
import hashlib
import json
from pathlib import Path
import time

from .library import query_text
from .library_expand_data import FOLDERS, MANIFEST, ROOT, index_for, selection
from .library_rerank import LIMIT, check_photos, eligible, pictures, qwen_engine, reorder
from .library_rerank_data import summary
from .library_rerank_eval import position

CUT = 2.0
RESULTS = ROOT/"cases"
METHODS = ("four","eight","adaptive")


def extend(scores,total):
    return len(scores)==LIMIT and total>LIMIT and max(scores)<CUT


def rank_record(hits,scores,target):
    n=len(scores)
    ordered=reorder(hits[:n],"qwen",scores)+hits[n:]
    assert sorted(r["id"] for r in hits)==sorted(r["id"] for r in ordered)
    top=next((d for row,d in zip(hits,scores) if row["id"]==ordered[0]["id"]),None)
    return dict(rank=position(ordered,target) if target else 0,reviewed=n,
                supported=top is not None and top>0)


def run_batch(chat,index,hits,query):
    import torch
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    scores=check_photos(chat,pictures(index,hits),query)
    torch.cuda.synchronize()
    elapsed=(time.perf_counter()-start)*1000
    assert len(scores)==len(hits)
    return dict(ms=round(elapsed,3),peak=round(torch.cuda.max_memory_allocated()/2**20,1),
                reserved=round(torch.cuda.max_memory_reserved()/2**20,1),scores=scores)


def measure(lib,chat,case):
    import torch
    target=case["target"]
    q=query_text(case["q"])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    data=lib.search(case["q"],"album","",0)
    torch.cuda.synchronize()
    hits=data["items"]
    assert len(hits)==data["total"]<=8
    record=dict(size=len(hits),initial=position(hits,target) if target else 0,
                search_ms=round((time.perf_counter()-start)*1000,3),
                search_peak=round(torch.cuda.max_memory_allocated()/2**20,1),
                reason=eligible(hits,q),batches=[])
    if not record["reason"]:
        for chunk in (hits[:LIMIT],hits[LIMIT:]):
            if chunk:
                record["batches"].append(run_batch(chat,lib.index,chunk,q))
    batches=record["batches"]
    first=batches[0]["scores"] if batches else []
    all_scores=first+(batches[1]["scores"] if len(batches)>1 else [])
    record["expanded"]=extend(first,len(hits))
    record["four"]=rank_record(hits,first,target)
    record["eight"]=rank_record(hits,all_scores,target)
    record["adaptive"]=record["eight" if record["expanded"] else "four"]
    return record,[row["name"] for row in hits]


def signature():
    # Bind a partial run to the exact methods and frozen cases.
    h=hashlib.sha256(MANIFEST.read_bytes())
    for file in ("library_expand_eval","library_expand_data","library_rerank","library_photos","library"):
        h.update(Path(__file__).with_name(file+".py").read_text(encoding="utf8").encode())
    return h.hexdigest()


def existing(cases,stamp):
    records={}
    for p in RESULTS.glob("*.json"):
        r=json.loads(p.read_bytes())
        assert r["stamp"]==stamp and p.name==f"{r['i']:03}.json"
        assert 0<=r["i"]<len(cases)
        records[r["i"]]=r
    return records


def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data),encoding="utf8")
    tmp.replace(path)


def export(records):
    rows=[{k:v for k,v in records[i].items() if k not in ("names","stamp")} for i in range(120)]
    (ROOT/"results.jsonl").write_bytes(b"".join((json.dumps(r)+"\n").encode() for r in rows))


def main():
    audit=selection()
    frozen=json.loads(MANIFEST.read_bytes())
    assert summary(audit)==frozen["gallery"]
    cases=frozen["cases"]
    assert len(cases)==len({query_text(r["q"]) for r in cases})==120
    assert [r["target"] for r in cases]==[n for k in FOLDERS for n in audit[k]["names"][:12]]+[""]*24
    RESULTS.mkdir(exist_ok=True)
    stamp=signature()
    records=existing(cases,stamp)
    if len(records)==len(cases):
        export(records)
        print("All measurements already saved.")
        return
    from .studio import Studio
    from PIL import Image
    import torch
    lib=Studio().library
    index_for(lib,audit)
    start=time.perf_counter()
    lib.encoder()
    chat,reason=qwen_engine(lib.app)
    if reason:
        raise RuntimeError(reason)
    check_photos(chat,[Image.new("RGB",(336,336),"gray")]*4,"一张灰色的画面")
    torch.cuda.synchronize()
    print("Warmup including loads (s)",round(time.perf_counter()-start,3),"resume",len(records),flush=True)
    for i,case in enumerate(cases):
        if i in records:
            continue
        row,names=measure(lib,chat,case)
        r=dict(stamp=stamp,i=i,names=names,**row)
        save(RESULTS/f"{i:03}.json",r)
        records[i]=r
        if (i+1)%10==0:
            print("saved",len(records),flush=True)
    export(records)


if __name__=="__main__":
    main()
