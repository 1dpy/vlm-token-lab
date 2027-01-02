"""No GPU, public photos or personal libraries needed for the contract tests."""
from collections import OrderedDict
import hashlib
import math
import threading
from types import SimpleNamespace

import pytest

from vlm_lab import library_conditions as cc
from vlm_lab.library_conditions_eval import manifest


def test_certain_and_uncertain():
    hint, atoms = cc.plan("穿黄色上衣的人在草地上奔跑，身后有一辆车，好像有只狗")
    assert hint.optional == "有只狗"
    assert len(atoms)==4 and "狗" not in "".join(v for _,v in atoms)
    assert ("color","黄色上衣") in atoms and ("scene","草地") in atoms
    assert cc.plan("穿红色上衣的骑手，衣服颜色记错了")[1] == ()


@pytest.mark.parametrize("text",["不知道","好像是红色上衣的人在雪地里","不是白色的狗","没有项圈的狗",
                                 "可能是公交车，可能是红色","一片草地",""])
def test_fallback(text):
    assert not cc.plan(text)[1]


@pytest.mark.parametrize(("scores","matrix","expected"),[
    ([-1,-2],[],([0,1], True)),
    ([1,-2],[[2,-2]],([0,1], True)),
    ([1,2],[[-1.9,3],[2,-1.1]],([0,1], False)),
    ([1,2],[[0,-2],[1,1]],([1,0], False)),
    ([1,-2],[],([0,1], False)),
])
def test_order_and_boundary(scores,matrix,expected):
    assert cc.decide([0,1],scores,matrix) == expected


@pytest.mark.parametrize("matrix",[[[1,2]], [[4],[8]], [[1,1],[0,math.nan]], [[4,1],[1,2,3]]])
def test_invalid_data(matrix):
    with pytest.raises(ValueError):
        cc.decide([0,1], [2,1],matrix)


def test_tail_is_recoverable():
    order = [1,3,2,0,4,5,6]
    out, weak = cc.decide(order,[-3,1,2,-1], [[2,-2.5],[1,2]])
    assert out == [2,1,3,0,4,5,6] and not weak
    assert order == [1,3,2,0,4,5,6]


def test_conditions_memo_and_failure(monkeypatch):
    q = "穿绿色衣服的人在公园跑步，旁边有辆自行车"
    hints, terms = cc.plan(q)
    rows = [{"id":4},{"id":7}]
    key = ("qwen",hashlib.sha256(hints.main.encode()).digest(),(4,7))
    app = SimpleNamespace(lock=threading.Lock())
    store = OrderedDict([(key,[1.,-2.])])
    lib = SimpleNamespace(app=app,reranker=SimpleNamespace(memo=store),index=None)
    monkeypatch.setattr(cc.rr,"qwen_engine",lambda app:(None,""))
    monkeypatch.setattr(cc.rr,"pictures",lambda ix,selected:[None]*len(selected))
    monkeypatch.setattr(cc,"grade",lambda chat,ps:[1]*len(ps))
    a = cc.review(lib,rows,q,rows,{})
    b = cc.review(lib,rows,q,rows,{})
    assert a[2]["used"]==len(terms) and b[2]["cache"] and b[2]["used"]==0
    assert cc.review(lib,rows,q,rows,dict(weak=True))[1]
    assert cc.review(lib,rows,q,rows[::-1],dict(reason="busy"))[:2] == (rows[::-1],False)
    assert cc.review(lib,rows,q+"还有白云",rows,{})[2]["reason"]=="missing"
    store.clear()
    store[key]=[1.,1.]
    with app.lock:
        assert cc.review(lib,rows,q,rows,{})[2]["reason"]=="busy"
    monkeypatch.setattr(cc,"grade",lambda chat,ps: (_ for _ in ()).throw(RuntimeError("test")))
    out,weak,meta = cc.review(lib,rows,q,rows,{})
    assert meta["reason"]=="RuntimeError" and not weak and out==rows and not app.lock.locked()


def test_frozen_manifest():
    groups, samples = manifest()
    assert sum(len(g["ids"]) for g in groups.values())==160
    assert all(cc.plan(c["q"])[0].optional for c in samples[128:152])
    for i in range(0,128,2):
        assert samples[i]["ref"]==samples[i+1]["ref"] and samples[i]["q"]!=samples[i+1]["q"]


def test_published_replay():
    from vlm_lab.library_conditions_check import evaluate
    from vlm_lab.library_conditions_report import render
    result = evaluate()
    m = result["methods"]
    assert [m[key]["hard_fp"] for key in ("fast","strict","verify","threshold","conditions")] == [64,55,30,4,28]
    assert m["conditions"]["positive"] == m["verify"]["positive"]
    assert m["conditions"]["soft"]["recall"] == 23
    assert m["conditions"]["both"] == 33
    assert result["changes"]["changed_cases"] == [58,72]
    assert result["cost"]["triggered"] == 108 and result["cost"]["extra_pairs"] == 453
    assert not result["eligible"]
    assert render().count("<article data-tags=")==168
