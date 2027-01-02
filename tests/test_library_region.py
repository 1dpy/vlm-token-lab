"""Region experiment invariants; does not touch personal galleries or weights."""
import json

import numpy as np
from PIL import Image
import pytest

from vlm_lab import library_region as region
from vlm_lab.library_region_eval import manifest


@pytest.mark.parametrize("text,key", [
    ("穿红色的上衣站在汽车旁边", ("top","红")),
    ("蓝色汽车旁边有人", ("car","蓝")),
    ("戴黄色头盔的滑雪者", ("helmet","黄")),
    ("蓝天，红色巴士", ("bus","红")),
    ("好像穿蓝色裤子", None),
    ("记不清衣服颜色", None),
    ("不是白色上衣", None),
    ("红色衣服和红色汽车", None),
    ("戴帽子的人", None),
    ("蓝色背景里有一顶帽子", None),
])
def test_attribute(text, key):
    assert region.attribute(text) == key


def test_occupancy_and_margin():
    for i, color in enumerate(["red", "blue", "yellow", "green", "black", "white"]):
        coverage = region.pixels(Image.new("RGB", (41, 52), color))
        assert coverage.argmax() == i
        entity = np.eye(len(region.COLORS))
        evidence = region.evidence(entity[i], coverage, entity)
        assert max(evidence) == evidence[i] == .024
        assert min(evidence) >= -.024


def test_cutoff_and_role():
    a = dict(name="a", similarity=.121)
    b = dict(name="b", similarity=.115)
    c = dict(name="c", similarity=.112)
    pool = [a, b, c]
    # A red car must not get a red shirt bonus.
    features = {"b":{"local":{"car":[.024]}}, "c":{"local":{"top":[.021]}}}
    key = ("top","红")
    assert region.order(pool, [a,b], key, features) == [c,a]
    assert region.order(pool, [a,b], ("car","红"), features) == [b,a]
    assert region.order(pool, [a,b], key, {}, "global") == [a,b]
    assert region.order(pool, [a,b], key, {}) == [a,b]
    assert region.order(pool, [a,b], None, features) == [a,b]
    assert region.order(pool, [], key, features) == []
    assert pool == [a,b,c]
    with pytest.raises(ValueError):
        region.order([b,c], [a,b], key, features)


def test_boundaries():
    groups, cases = manifest()
    assert sum(len(g["ids"]) for g in groups.values()) == 192
    assert len({c["target"] for c in cases[:128]}) == 128
    assert sum("foil" in c for c in cases) == 63
    assert all(not region.attribute(c["q"]) for c in cases if c["group"] == "vague")


def test_published_records():
    from vlm_lab.library_region_check import evaluate
    from vlm_lab.library_region_eval import MANIFEST
    from vlm_lab.library_region_report import render
    report = evaluate(public=True)
    assert report["clear"]["top1"] == [67, 67, 64, 70, 70]
    assert report["clear"]["top3"] == [82, 83, 82, 86, 86]
    assert report["clear"]["recall"] == [89, 94, 90, 89, 89]
    assert report["clear"]["ci95_pp"] == [-4.17, 10.42]
    assert report["pair"]["wins"] == [60, 61, 62]
    assert not report["eligible"] and not report["vague"]["changed"]
    assert (report["near"]["returned"], report["far"]["returned"]) == (12, 2)
    records = [json.loads(r) for r in (MANIFEST.parent/"region-results.jsonl").read_bytes().splitlines()]
    assert sum(x["shown"] for x in records) == sum(x["n"] for x in records)
    assert render().count("<tr data-tags=") == 152
