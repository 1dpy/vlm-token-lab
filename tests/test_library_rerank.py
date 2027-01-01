"""Photo review must never add media, replace the initial filter or require a GPU by default."""
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from vlm_lab import library_rerank as rr
from vlm_lab.library import Index, InvalidMedia
from vlm_lab.library_rerank_check import check, PUBLIC, replay_development
from vlm_lab.studio import Studio


QUERY = "穿红色上衣的自行车手"


def rows(n=6):
    return [dict(id=i+1,kind="album",similarity=.13-i*.003) for i in range(n)]


@pytest.fixture
def lib(tmp_path):
    library=Studio().library
    library.index=Index(tmp_path/"db")
    return library


@pytest.mark.parametrize("items,q,why",[
    ([],QUERY,"few"),(rows(1),QUERY,"few"),(rows(),"红！色","short"),
    ([rows()[0],dict(rows()[1],kind="video")],QUERY,"scope"),
    ([rows()[0],dict(rows()[1],similarity=.1079)],QUERY,"lead"),
])
def test_skips_before_loading(lib,items,q,why):
    out,meta=lib.reranker.apply(items,q,"qwen")
    assert out is items and meta["reason"]==why and not meta["used"]
    assert lib.app.engine is None and not lib.reranker.memo


def test_boundary_and_stable_ties():
    items=[rows()[0],dict(rows()[1],similarity=.108)]
    assert rr.eligible(items,QUERY)==""
    same=[dict(r,similarity=.12) for r in items]
    assert rr.reorder(same,"qwen",[2,2])==same
    assert rr.reorder(items,"qwen",[0,1])==items


def fake_model(monkeypatch,score):
    monkeypatch.setattr(rr,"qwen_engine",lambda app:(object(),""))
    monkeypatch.setattr(rr,"pictures",lambda idx,items:[r["id"] for r in items])
    monkeypatch.setattr(rr,"check_photos",score)


def test_stable_set_cache_and_clear(lib,monkeypatch):
    calls=[]
    def score(chat,images,q):
        calls.append((images,q))
        return [-2,4,0,1]
    fake_model(monkeypatch,score)
    items=rows()
    out,meta=lib.reranker.apply(items,QUERY,"qwen")
    assert meta["used"]==4 and meta["changed"] and not meta["cache"]
    assert out[0]["id"]==2 and out[4:]==items[4:]
    assert sorted(r["id"] for r in out)==list(range(1,7))
    assert items==rows() and calls==[([1,2,3,4],QUERY)]
    again,cached=lib.reranker.apply(items,QUERY,"qwen")
    assert cached["cache"] and again==out and len(calls)==1
    lib.reranker.apply(items,QUERY+"和路牌","qwen")
    lib.reranker.apply([dict(items[0],id=55)]+items[1:],QUERY,"qwen")
    assert len(calls)==3
    lib.queries[QUERY]=(1,2)
    lib.app.clear()
    assert not lib.reranker.memo and not lib.queries


@pytest.mark.parametrize("bad,why",[([float("nan")]*4,"error"),([0],"error"),
                                     (RuntimeError("CUDA out of memory"),"memory")])
def test_bad_model_never_cached(lib,monkeypatch,bad,why):
    def score(*args):
        if isinstance(bad,Exception):
            raise bad
        return bad
    fake_model(monkeypatch,score)
    items=rows()
    out,meta=lib.reranker.apply(items,QUERY,"qwen")
    assert out is items and meta["reason"]==why
    assert not lib.app.lock.locked() and not lib.reranker.memo


def test_model_guard_does_not_evict_lab(lib,monkeypatch):
    torch=pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    assert rr.qwen_engine(lib.app)==(None,"device")
    monkeypatch.setattr(torch.cuda,"is_available",lambda:True)
    lib.app.engine=SimpleNamespace(active="video")
    assert rr.qwen_engine(lib.app)==(None,"busy")
    lib.app.engine=None
    monkeypatch.setattr(torch.cuda,"mem_get_info",lambda:(4096*2**20,8192*2**20))
    assert rr.qwen_engine(lib.app)==(None,"memory")
    monkeypatch.setattr(torch.cuda,"mem_get_info",lambda:(6000*2**20,8192*2**20))
    monkeypatch.setattr(rr.get_qwen,"available",lambda:False)
    assert rr.qwen_engine(lib.app)==(None,"missing")
    with lib.app.lock:
        assert lib.reranker.apply(rows(),QUERY,"qwen")[1]["reason"]=="busy"
    assert lib.app.engine is None


def test_light_only_uses_requested_evidence(lib,monkeypatch):
    monkeypatch.setattr(rr,"pictures",lambda *_:[Image.new("RGB",(10,10),c) for c in ("blue","red")])
    items=rows(2)
    out,meta=lib.reranker.apply(items,QUERY,"light")
    assert out==items[::-1] and meta["used"]==2 and lib.app.engine is None
    assert lib.reranker.apply(items,"有人切胡萝卜","light")[1]["reason"]=="no_cue"
    assert rr.clauses("白狗在草地上，旁边有黄色皮球")==["白狗在草地上","黄色皮球"]


def test_requests_do_not_leak_into_other_tabs(lib,monkeypatch):
    lib.queries[QUERY]=(None,None)
    monkeypatch.setattr(lib.index,"rank",lambda *args,**kwargs:rows(4))
    fake_model(monkeypatch,lambda *_:[-2,4,0,1])
    req=dict(action="search",scope="album",q=QUERY)
    assert lib.action(dict(action="state"))["photoReview"]
    assert lib.action(req)["review"] is None
    for scope in ("video","all"):
        assert lib.action(dict(req,scope=scope,rerank="qwen"))["review"] is None
    assert lib.action(dict(req,q="",rerank="qwen"))["review"] is None
    with pytest.raises(InvalidMedia):
        lib.action(dict(req,rerank="remote"))
    assert not lib.reranker.memo
    result=lib.action(dict(req,rerank="qwen"))
    assert result["items"][0]["id"]==2 and result["review"]["changed"]
    assert lib.action(req)["items"][0]["id"]==1
    monkeypatch.setattr(lib.index,"rank",lambda *args,**kwargs:[])
    assert lib.action(dict(req,rerank="qwen"))["items"]==[]


def test_development_replay():
    results=replay_development()
    assert results["base"]==results["light"]==24
    assert [results[k]["top1"] for k in ("0.018","0.040","0.080")]==[25,28,28]
    assert results["0.040"]["loss"]<results["0.080"]["loss"]


def test_frozen_paired_records_and_denominator():
    records=[json.loads(row) for row in (PUBLIC/"rerank-results.jsonl").read_bytes().splitlines()]
    summary=check(records,json.loads((PUBLIC/"rerank-queries.json").read_bytes()))
    assert [summary[m]["top1"] for m in ("base","light","qwen")]==[87,86,103]
    assert {summary[m]["top8"] for m in ("base","light","qwen")}=={122}
    assert summary["qwen"]["ci95_pp"]==[6.25,18.75]
    assert summary["qwen"]["gain"]==17 and summary["qwen"]["loss"]==1
    assert summary["qwen"]["applied"]==86 and summary["qwen"]["warm_n"]==85
