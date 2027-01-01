"""Optional rejection of a whole photo result, without destroying any candidate."""
from hashlib import sha256
import time

from . import library_rerank as rr


def decide(rows,scores):
    """Check all reviewed candidates and return a proposed order."""
    if not rows or len(scores)!=min(rr.LIMIT,len(rows)):
        raise ValueError("Missing candidate scores")
    head=rows[:rr.LIMIT]
    ordered=rr.reorder(head,"qwen",scores)  # also checks finiteness
    return ordered+rows[rr.LIMIT:], all(s<0 for s in scores)


def verify(lib,rows,query):
    start=time.perf_counter()
    meta=dict(method="verify",used=0,cache=False,cold=False,reason="",ms=0.,weak=False)
    if not rows or not query or any(r["kind"]!="album" for r in rows):
        return rows,dict(meta,reason="few" if not rows else "scope")
    app=lib.app
    if not app.lock.acquire(blocking=False):
        return rows,dict(meta,reason="busy")
    try:
        head=rows[:rr.LIMIT]
        key=("qwen",sha256(query.encode()).digest(),tuple(row["id"] for row in head))
        memo=lib.reranker.memo
        scores=memo.get(key)
        if scores is None:
            meta["cold"]=getattr(app.engine,"active",None)!="chat"
            chat,reason=rr.qwen_engine(app)
            if reason:
                meta["reason"]=reason
                return rows,meta
            scores=rr.check_photos(chat,rr.pictures(lib.index,head),query)
        else:
            memo.move_to_end(key)
            meta["cache"]=True
        ordered,weak=decide(rows,scores)
        if rr.eligible(rows,query):
            ordered=rows
        memo[key]=scores
        if len(memo)>128:
            memo.popitem(last=False)
        meta.update(used=len(head),weak=weak,changed=ordered[0]["id"]!=head[0]["id"],
                    original=head[0]["id"])
        return ordered,meta
    except Exception as exc:
        print("Photo match check:",type(exc).__name__,flush=True)
        meta["reason"]="memory" if "out of memory" in str(exc).lower() else "error"
        return rows,meta
    finally:
        meta["ms"]=round((time.perf_counter()-start)*1000,2)
        app.lock.release()
