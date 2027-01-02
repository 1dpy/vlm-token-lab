"""Clarification is one reversible permutation, only on visible photos."""
from io import BytesIO
from itertools import product
import json

import numpy as np
from PIL import Image
import pytest

from vlm_lab import library_ask as ask
from vlm_lab.library import InvalidMedia, query_text
from vlm_lab.library_ask_check import PUBLIC, manifest, outcome, report
from vlm_lab.studio import Studio


def test_no_leading_or_hidden_group():
    photo = dict(kind="album", similarity=.13)
    rows = [photo, dict(photo, similarity=.115)]
    assert ask.eligible(rows, "猫")
    assert not ask.eligible(rows, "猫", True)
    assert not ask.eligible(rows, "")
    assert not ask.eligible(rows[:1], "猫")
    assert not ask.eligible([photo, dict(photo, similarity=.1)], "猫")
    assert not ask.eligible([photo, dict(photo, kind="video")], "猫")
    assert not ask.eligible([photo]*17, "猫")


def test_contrast_and_ambiguity():
    values = np.full((4, len(ask.AXES)), np.nan)
    values[:,0] = [12, 10, 6, -4]
    assert not ask.contrast(values, "猫")
    values[:,1] = [-25, 12, 10, 0]
    values[:,3] = [1.4,1.4,.6,.5]
    cards = ask.cards(ask.contrast(values, "猫"))
    assert len(cards) == 2 and cards[0]["key"] == "people"
    assert cards[0]["yesOrder"][0] == 1 and cards[0]["noOrder"][0] == 0
    assert len(ask.contrast(values, "有人在逗猫")) == 1
    assert not ask.contrast(values, "有人在逗猫的横图")


def test_pixels_and_no_probes():
    def cues(color):
        f = BytesIO()
        Image.new("RGB",(256,128),color).save(f,"JPEG")
        return ask.pixels(f.getvalue())
    a = np.full((2,len(ask.AXES)),np.nan)
    a[:,3:] = [cues("blue"), cues("white")]
    options = {ax.key:v for _,ax,v in ask.contrast(a,"窗户")}
    assert options == {"blue":[1,-1],"mono":[-1,1],"light":[1,-1]}


def test_order_reversible_and_bounded():
    for votes in product((-1,0,1),repeat=5):
        assert ask.order(votes,0) == list(range(5))
        for s in (1,-1):
            idx = ask.order(votes,s)
            assert sorted(idx) == list(range(5))
            assert idx.index(0) < idx.index(4)
            for k in set(votes):
                assert [i for i in idx if votes[i]==k] == [i for i,v in enumerate(votes) if v==k]
    assert outcome(2, ("people",[-1,1]), "?"*9) == 2
    assert outcome(2, ("people",[-1,1]), "?+"+"?"*7) == 1
    assert outcome(2, ("people",[-1,1]), "?+"+"?"*7, True) == 2


@pytest.mark.parametrize("req",[dict(scope="video"),dict(scope="all"),dict(scope="album",channel="words"),
                               dict(scope="album",clarify=1)])
def test_bad_requests(req):
    with pytest.raises(InvalidMedia):
        Studio().library.action({"action":"search","q":"孩子","clarify":True,**req})


def test_fallback_and_weak_check(monkeypatch):
    lib = Studio().library
    with lib.app.lock:
        assert ask.prompts(lib) is None
    rows = [dict(id=i,kind="album",similarity=.13) for i in (1,2)]
    lib.queries["一只猫"] = (None,None)
    monkeypatch.setattr(lib.index,"rank",lambda *a,**kw:rows)
    monkeypatch.setattr("vlm_lab.library_http.verify",lambda *a:(rows,{"weak":True}))
    def should_not_run(*a):
        raise AssertionError
    monkeypatch.setattr(ask,"prompts",should_not_run)
    result = lib.search("一只猫","album","",0,rerank="verify",clarify=True)
    assert result["review"]["weak"] and "questions" not in result
    monkeypatch.setattr(ask,"prompts",lambda lib:None)
    monkeypatch.setattr(ask,"measurements",lambda *a:None)
    assert ask.suggest(lib,rows,"一只猫") == []


def test_locked_independence():
    g,cases,ids = manifest()
    old = set()
    for name in ("memory","rerank","abstain","expand"):
        rows = json.loads((PUBLIC/(name+"-queries.json")).read_bytes())["cases"]
        if isinstance(rows,dict):
            rows = sum(rows.values(), [])
        old.update(query_text(x.get("q",x.get("query",""))) for x in rows)
    assert not old & {query_text(c["q"]) for c in cases}
    previous = json.loads((PUBLIC/"memory-ids.json").read_bytes())
    assert not set(ids) & {n for batch in previous.values() for n in batch}


def test_public_summary():
    rows = [json.loads(line) for line in (PUBLIC/"ask-results.jsonl").read_bytes().splitlines()]
    result = report(rows)
    a,b = result["fast"],result["checked"]
    assert a["automatic"] and not b["automatic"]
    assert a["counts"]["baseline"] == [54,70,83]
    assert a["counts"]["adaptive"] == [60,74,83]
    assert a["counts"]["uniform"][0] == 61
    assert a["counts"]["mixed"][0] == 54.3
    assert a["counts"]["reverse"][0] == 33
    assert b["counts"]["baseline"] == [65,76,83]
    assert b["counts"]["adaptive"] == [67,75,83]
    assert a["fp"] == 23 and b["fp"] == 3
    assert a["asked"] == 62 and a["answered"] == 56
    assert all(not row["checked"] for row in rows if row["weak"])
