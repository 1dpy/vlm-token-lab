"""No weights or personal gallery required."""
import json

import numpy as np
import pytest

from vlm_lab import library_memory as memory
from vlm_lab.library import Index, InvalidMedia, query_text
from vlm_lab.library_memory_check import MANIFEST, PUBLIC, report
from vlm_lab.studio import Studio


def test_language_clues():
    assert memory.parse("我记得有只狗子在草地上跑，没准是下雨天")==memory.Hints("有只狗在草地上跑","下雨天")
    assert memory.parse("去年出去玩拍的那张，俩人在山坡上骑单车").main=="两个人在山坡上骑自行车"
    assert memory.parse("我记得白色的猫趴在沙发上，颜色我记不清了").main=="猫趴在沙发上"
    assert memory.parse("好像是一只猫在窗台上").main=="一只猫在窗台上"
    assert memory.parse("可能是一辆车").optional==""
    assert memory.parse("没有人的滑雪场，应该是蓝天")==memory.Hints("没有人的滑雪场，应该是蓝天")
    assert memory.parse("一个人从桥上走过").main=="一个人从桥上走过"
    assert memory.describe("聚餐，可能是中午","桌上有花")==memory.Hints("聚餐，中午，桌上有花")


def test_joint_text_encoding():
    class Encoder:
        def __init__(self):
            self.calls=[]
        def texts(self,queries):
            self.calls.append(queries)
            return np.eye(len(queries),3,dtype=np.float32)
    m=Encoder()
    a,b=memory.vectors(m,memory.Hints("小狗在跑","黑色"))
    assert len(m.calls)==1 and m.calls[0][1]=="小狗在跑，黑色"
    assert np.allclose(b,[.68,.15,.17]) and np.allclose(a,[1,0,0])


@pytest.mark.parametrize("args",[dict(scope="all",recall=True),dict(scope="video",recall=True),
    dict(scope="album",recall=1),dict(scope="album",detail="窗户"),dict(scope="album",recall=True,channel="words"),
    dict(scope="album",recall=True,detail="线"*81)])
def test_scope_validation(args):
    with pytest.raises(InvalidMedia):
        Studio().library.action(dict(action="search",q="在水边",**args))


def test_recall_separate_keys_and_correct_prompt(tmp_path,monkeypatch):
    lib=Studio().library
    lib.index=Index(tmp_path)
    recorded=[]
    def features(enc,h):
        recorded.append(h)
        return np.ones(2),np.ones(2)
    monkeypatch.setattr(memory,"vectors",features)
    monkeypatch.setattr(lib,"encoder",lambda:None)
    monkeypatch.setattr(lib.index,"rank",lambda *args,**kw:[])
    prompts=[]
    def verify(lib,items,q):
        prompts.append(q)
        return [],{}
    monkeypatch.setattr("vlm_lab.library_http.verify",verify)
    req=dict(action="search",scope="album",q="我记得孩子在奔跑，可能穿了红色衣服",recall=True)
    first=lib.action(req)
    assert first["hints"]["main"]=="孩子在奔跑" and first["hints"]["optional"]=="穿了红色衣服"
    lib.action(dict(req,rerank="verify"))
    assert len(recorded)==1 and prompts==["孩子在奔跑"]
    lib.action(dict(req,q=req["q"].replace("红","黄")))
    lib.action(dict(req,detail="背景有花",rerank="verify"))
    assert len(recorded)==3 and prompts[-1]=="孩子在奔跑，背景有花"
    assert lib.action(dict(action="state"))["memorySearch"]
    lib.app.clear()
    assert not lib.queries


def test_frozen_cases_are_new():
    a=json.loads(MANIFEST.read_bytes())
    texts={query_text(c["q"]) for c in a["cases"]}
    assert len(texts)==144
    assert sum(g["size"] for g in a["gallery"].values())==384
    assert len({c["target"] for c in a["cases"] if c["target"]})==96
    for f in ("abstain-queries","expand-queries"):
        old=json.loads((PUBLIC/(f+".json")).read_bytes())["cases"]
        assert not texts & {query_text(c["q"]) for c in old}
        assert not {c["target"] for c in a["cases"] if c["target"]} & {c["target"] for c in old}


def test_reproduce_visible_outcomes():
    rows=[json.loads(line) for line in (PUBLIC/"memory-results.jsonl").read_bytes().splitlines()]
    for row in rows:
        for key,metrics in row.items():
            if key!="i":
                assert all(isinstance(v,(list,int,float,bool)) for v in metrics.values())
    results=report(rows)
    a,b=results["fast"],results["checked"]
    assert [a[key]["top1"] for key in ("original","memory")]==[46,49]
    assert [b[key]["top1"] for key in ("original","memory")]==[51,61]
    assert [b[key]["fp"] for key in ("original","memory")]==[9,8]
    assert not a["meets_counts"] and b["meets_counts"]
    assert b["detail"]["original_detail"]["top1"]==b["detail"]["memory_detail"]["top1"]==18
    assert b["unmarked"]["original"]["top1"]==b["unmarked"]["memory"]["top1"]==2
