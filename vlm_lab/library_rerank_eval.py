"""Run the bounded photo review comparison on local evaluation directories only."""
import argparse
import json
from pathlib import Path
import time

from .library import Index, query_text
from .library_rerank_data import GALLERIES, WORK, PUBLIC, select, summary

METHODS = ("light","qwen")


class AuditIndex(Index):
    """Expose only the frozen gallery to the application; leave all source files in place."""
    def __init__(self,folder,names):
        super().__init__(folder)
        self.names=names
        self.view=None

    def banks(self):
        if self.view is None:
            self.view=[]
            for key,title,kind,d,ids,names,times,vectors in super().banks():
                keep=[i for i,n in enumerate(names) if n in self.names]
                self.view.append((key,title,kind,d,*[tuple(x[i] for i in keep) for x in (ids,names,times)],
                                  vectors[keep]))
            assert sum(len(b[4]) for b in self.view)==len(self.names)
        return self.view


def gallery(lib,group,audit,prepare=False):
    folders=GALLERIES[group]
    names={name for f in folders for name in audit[f]["names"]}
    index=AuditIndex(WORK/group,names)
    lib.index=index
    lib.reranker.memo.clear()
    for folder in folders:
        if prepare:
            out=index.build("album",Path("data",folder),lib.encoder,lib.stop,lambda **kw:None)
            print(folder,out,flush=True)
    index.banks()
    return index


def position(rows,goal):
    return next((i for i,row in enumerate(rows,1) if row["name"]==goal),0)


def compare(lib,case):
    import torch
    text=case["query"]
    q=query_text(text)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin=time.perf_counter()
    data=lib.search(text,"album","",0)
    torch.cuda.synchronize()
    base_ms=round((time.perf_counter()-begin)*1000,2)
    hits=data["items"]
    assert data["total"]==len(hits)<=8
    record=dict(base=position(hits,case["name"]),size=len(hits),base_ms=base_ms,
                before_allocated=round(torch.cuda.memory_allocated()/2**20,1))
    for method in METHODS:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        out,meta=lib.reranker.apply(hits,q,method)
        torch.cuda.synchronize()
        ms=round((time.perf_counter()-start)*1000,2)
        assert sorted(z["id"] for z in hits)==sorted(z["id"] for z in out)
        assert not meta["cache"]
        row=dict(rank=position(out,case["name"]),ms=ms,reason=meta["reason"],n=meta["used"],
                 cold=meta["cold"],peak=round(torch.cuda.max_memory_allocated()/2**20,1),
                 reserved=round(torch.cuda.max_memory_reserved()/2**20,1))
        if meta["used"]:
            then=time.perf_counter()
            again,cache=lib.reranker.apply(hits,q,method)
            row["cache_ms"]=round((time.perf_counter()-then)*1000,3)
            assert cache["cache"] and again==out
        record[method]=row
    return record


def main():
    from .studio import Studio
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Build the two private feature indexes only")
    args=parser.parse_args()
    lib=Studio().library
    audit_file=WORK/"selection.json"
    audit=json.loads(audit_file.read_bytes()) if audit_file.exists() else select()
    if args.prepare:
        for group in GALLERIES:
            gallery(lib,group,audit,True)
        return
    frozen=json.loads((PUBLIC/"rerank-queries.json").read_bytes())
    assert frozen["collections"]==summary(audit)
    out=WORK/"results.jsonl"
    if out.exists():
        raise SystemExit("Existing evaluation retained. Check runs/album-review/results.jsonl.")
    # Charge a fresh query's recall separately. Load the retrieval encoder before timing.
    before=time.perf_counter()
    lib.encoder()
    print("retrieval_load_s",round(time.perf_counter()-before,3),flush=True)
    for group,folders in GALLERIES.items():
        gallery(lib,group,audit)
        lib.queries.clear()
        targets=[n for f in folders for n in audit[f]["targets"]]
        cases=frozen["cases"][group]
        assert [r["name"] for r in cases]==targets
        assert len({query_text(r["query"]) for r in cases})==64
        for i,case in enumerate(cases):
            row=dict(group=group,i=i,**compare(lib,case))
            with out.open("a",encoding="utf8") as log:
                print(json.dumps(row),file=log)
            if i%12==0 or i==63:
                print(group,i+1,row["qwen"]["ms"],row["qwen"]["reason"],flush=True)


if __name__=="__main__":
    main()
