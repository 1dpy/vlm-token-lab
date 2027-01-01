import json
import pytest

from vlm_lab import library_rerank as rr
from vlm_lab.library_abstain_check import PUBLIC, report
from vlm_lab.library_match import decide, verify
from vlm_lab.library import Index
from vlm_lab.studio import Studio


def photos(n):
    return [dict(id=i+1,kind="album",similarity=.14-i*.002) for i in range(n)]


@pytest.fixture
def lib(tmp_path):
    lib=Studio().library
    lib.index=Index(tmp_path/"local")
    return lib


@pytest.mark.parametrize("scores,flag",[
    ([-1],True),([-1,0],False),([-1,-2,1],False),([-1,-2,-3,-.01],True)
])
def test_requires_all_checked_to_disagree(scores,flag):
    items=photos(8 if len(scores)==4 else len(scores))
    out,weak=decide(items,scores)
    assert weak is flag
    assert sorted(x["id"] for x in out)==[r["id"] for r in items]
    assert out[4:]==items[4:]


def test_empty_mixed_busy_or_unavailable(lib,monkeypatch):
    for items in ([],[dict(kind="video")]):
        assert not verify(lib,items,"一张照片")[1]["weak"]
    with lib.app.lock:
        assert verify(lib,photos(1),"一张照片")[1]["reason"]=="busy"
    monkeypatch.setattr(rr,"qwen_engine",lambda app:(None,"missing"))
    items=photos(2)
    out,meta=verify(lib,items,"照片")
    assert out is items and not meta["weak"] and meta["reason"]=="missing"
    assert not lib.app.lock.locked() and not lib.reranker.memo


def test_check_reuses_scores_and_keeps_unreviewed_tail(lib,monkeypatch):
    q="院子里两个人在打羽毛球"
    lib.queries[q]=(None,None)
    calls=[]
    def run(chat,pics,text):
        calls.append(len(pics))
        return [-2,-1,-2,-1][:len(pics)]
    monkeypatch.setattr(rr,"qwen_engine",lambda app:(object(),""))
    monkeypatch.setattr(rr,"pictures",lambda idx,head:head)
    monkeypatch.setattr(rr,"check_photos",run)
    monkeypatch.setattr(lib.index,"rank",lambda *args,**kwargs:photos(8))
    req=dict(action="search",q=q,scope="album")
    assert lib.action(dict(action="state"))["matchCheck"]
    assert lib.action(req)["review"] is None
    assert not lib.action(dict(req,scope="all",rerank="verify"))["review"]
    old=lib.action(dict(req,rerank="qwen"))
    checked=lib.action(dict(req,rerank="verify"))
    assert checked["review"]["cache"] and checked["review"]["weak"]
    assert checked["items"]==old["items"] and len(checked["items"])==8
    assert calls==[4]
    monkeypatch.setattr(lib.index,"rank",lambda *args,**kwargs:photos(1))
    assert lib.action(dict(req,rerank="qwen"))["review"]["reason"]=="few"
    assert lib.action(dict(req,rerank="verify"))["review"]["weak"]
    assert calls==[4,1]
    monkeypatch.setattr(lib.index,"rank",lambda *args,**kwargs:[])
    assert lib.action(dict(req,rerank="verify"))["items"]==[]
    assert calls==[4,1]


def test_no_hiding_on_bad_logits(lib,monkeypatch):
    monkeypatch.setattr(rr,"qwen_engine",lambda app:(object(),""))
    monkeypatch.setattr(rr,"pictures",lambda idx,head:head)
    monkeypatch.setattr(rr,"check_photos",lambda *args:[float("nan")])
    out,meta=verify(lib,photos(1),"自行车")
    assert out==photos(1) and not meta["weak"] and meta["reason"]=="error"
    assert not lib.reranker.memo


def test_abstain_records_and_correction():
    rows=[json.loads(x) for x in (PUBLIC/"abstain-results.jsonl").read_bytes().splitlines()]
    assert not any("names" in row or "sig" in row for row in rows)
    r=report(rows)
    assert r["collapse_on_request"]
    assert [r[x]["fp"] for x in ("quick","strict","four","first_only","unanimous")]==[43,25,43,6,9]
    assert r["label_audit"]["fp"]["four"]==42
    assert r["label_audit"]["fp"]["unanimous"]==8
    for m in ("four","unanimous"):
        assert r[m]["top1"]==62 and r[m]["retained"]==63
