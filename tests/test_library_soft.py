"""Graded answers, source restrictions and refusal boundaries. No weights required."""
from itertools import product

import numpy as np
import pytest

from vlm_lab import library_soft as soft, library_ask as ask
from vlm_lab.library import InvalidMedia
from vlm_lab.studio import Studio


@pytest.mark.parametrize(("axis","text","side","strength"),[
    ("inside","我觉得应该是室外吧",-1,"likely"),
    ("blue","大概率是蓝色的",1,"likely"),
    ("shape","好像竖着拍的",-1,"low"),
    ("people","可能没人",-1,"low"),
    ("people","有人",1,"sure"),
    ("water","应该没看到水面",-1,"likely"),
    ("light","我印象中偏暗",1,"low"),
    ("mono","彩色照片",-1,"sure"),
    ("red","应该没有大块红色",-1,"likely"),
    ("green","绿色不多",-1,"sure"),
    ("blue","是蓝色，但我记不清了",0,"skip"),
    ("inside","跳过",0,"skip"),
])
def test_typed_answer(axis,text,side,strength):
    reply = Studio().library.action(dict(action="reply",axis=axis,text=text))
    assert reply["reply"] == dict(side=side,strength=strength)


@pytest.mark.parametrize(("axis","text"),[
    ("inside","大概率蓝色"), ("inside","室外还是室内"), ("shape","横的竖的"),
    ("inside","不是室内"), ("blue","不一定是蓝色"), ("people","")
])
def test_ambiguous(axis,text):
    assert soft.parse(axis,text) is None


def test_order_preserves_strong_and_abstention():
    for v in product((-1,0,1),repeat=4):
        for d in (-1,1):
            s = [.139,.13,.133,.122]
            assert soft.order(v,d,"sure",s)==ask.order(v,d)
            assert soft.order(v,0,"skip",s)==[0,1,2,3]
            for t in ("low","likely"):
                assert sorted(soft.order(v,d,t,s))==list(range(4))
    v = [-1,1,1]
    assert soft.order(v,1,"low",[.14,.13,.12])[0]==0
    assert soft.order(v,1,"low",[.14,.139,.12])[0]==1
    assert soft.order(v,1,"likely",[.14,.13,.12])[0]==1


def test_restricted_pool():
    class Index:
        def banks(self):
            for src,kind,offset in [("target","album",0),("other","album",10),("film","video",20)]:
                yield src,"folder",kind,None,list(range(offset,offset+4)),list("abcd"),[],np.array([[.11],[.09],[.079],[.061]])
    rows=soft.pool(Index(),np.ones(1),"target","balanced",[dict(id=0,similarity=.11)])
    assert [x["id"] for x in rows]==[1,2]
    assert soft.extra([0,1,-1,1,1],1,"sure")==[1,3]
    assert soft.extra([0,1,-1,1,1],1,"likely")==[1]
    assert not soft.extra([1,1],1,"low")
    assert not soft.extra([1,1],0,"skip")


def test_ticket_expires_on_new_search_and_verification(monkeypatch):
    lib = Studio().library
    lib.queries["那只猫"]=(None,np.ones(2))
    rows=[dict(id=i,kind="album",similarity=.13) for i in (1,2)]
    monkeypatch.setattr(lib.index,"rank",lambda *a,**kw:rows)
    monkeypatch.setattr(soft,"suggest",lambda lib,rows,q,weak:[] if weak else [dict(key="inside")])
    monkeypatch.setattr("vlm_lab.library_http.verify",lambda *a:(rows,dict(weak=True)))
    monkeypatch.setattr(soft,"pool",lambda *a:[dict(id=3)])
    monkeypatch.setattr(soft,"evidence",lambda *a:[1])
    params=dict(q="那只猫",scope="album",key="",offset=0,clarify=True)
    initial=lib.search(**params)
    req=dict(action="supplement",ticket=initial["ticket"],axis="inside",side=1,strength="likely")
    assert lib.action(req)["items"][0]["id"]==3
    for invalid in [dict(axis="red"),dict(side=True),dict(strength="low"),dict(ticket="other")]:
        with pytest.raises(InvalidMedia):
            lib.action({**req,**invalid})
    refused=lib.search(**params,rerank="verify")
    assert "questions" not in refused and "ticket" not in refused
    with pytest.raises(InvalidMedia):
        lib.action(req)
    assert "ticket" not in lib.search(**params,rerank="light")
    req["ticket"]=lib.search(**params)["ticket"]
    lib.app.clear()
    with pytest.raises(InvalidMedia):
        lib.action(req)
