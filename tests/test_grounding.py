import json

import pytest

from vlm_lab.chat_results import EX, overlap, paired, photo_summary, read_records, video_summary
from vlm_lab.grounding import Target, describe, iou, rank, target
from vlm_lab.visual_help import choose_tool


@pytest.mark.parametrize("q,phrase", [
    ("请帮我框出左边的红色汽车", "red car"),
    ("小狗在图中哪里？", "dog"),
    ("请定位一下图里的水杯", "drinking glass"),
    ("右侧的手机在哪里？", "cell phone"),
    ("哪边的图片在哪里？", None),
    ("请问墙上的画在哪里？", "picture on the wall"),
    ("它的把手在哪儿？", None),
    ("左边的猫和右边的狗在哪里？", None),
    ("烤箱门把手在哪里？", None),
    ("Where is the backpack?", "backpack"),
    ("Where is it?", None),
    ("Where is the girl behind the door?", None),
    ("Find an accordion", "accordion"),
    ("请问图片中的屏幕在哪里", "screen"),
    ("帮我框出图上的路牌", "road sign"),
])
def test_target(q, phrase):
    parsed = target(q)
    assert (parsed.phrase if parsed else None) == phrase
    if parsed:
        assert choose_tool("auto", q, []) == "locate"


def test_reading_keeps_priority_when_requesting_text():
    assert choose_tool("auto", "屏幕上写着什么？", []) == "read"
    assert choose_tool("auto", "请读出路牌上的文字", []) == "read"
    assert choose_tool("auto", "请找出写着北京的路牌", []) == "read"


def test_location_direction_and_roi():
    objects = [(.80, [.6, .2, .8, .8]), (.42, [-.01, .1, .2, .5]),
               (.40, [.01, .1, .2, .5]), (.18, [.005, .05, .08, .2])]
    result = rank(objects, target("左边的花瓶在哪里？"), [.2, .3, .8, .9])
    assert len(result) == 1 and result[0]["box"] == [.2, .36, .32, .6]
    assert result[0]["source"] == "model" and result[0]["score"] == .42
    assert rank(objects, target("右边的花瓶在哪里？"))[0]["score"] == .8
    assert not rank(objects[:1], target("左边的花瓶在哪里？"))


def test_bad_detections_duplicates_and_stable_order():
    items = [(.9, [.01,.01,.02,float("nan")]), (.6,[.2,.3,.35,.7]),
             (.7,[.21,.3,.35,.7]), (.58,[.7,.3,.95,.7]),
             (.8,[.3,.5,.2,.7]), (.19,[.1,.1,.8,.8])]
    boxes = rank(items, Target("人", "person"))
    assert [x["score"] for x in boxes] == [.7,.58]
    assert boxes[1]["box"] == [.7,.3,.95,.7]
    assert rank([(.1,[.1,.2,.4,.6])], Target("人", "person")) == []


def test_first_result_and_fallback_only():
    ref = [0.,0.,.2,.2]
    wrong = [.4,.1,.7,.7]
    row = dict(reference=ref, qwen=ref, candidates=[{"box":wrong},{"box":ref}])
    assert overlap(row) == (1.,0.)
    assert overlap(dict(row,candidates=[])) == (1.,1.)
    assert overlap(dict(row,candidates=[],qwen=None)) == (0.,0.)
    assert iou([0,0,.5,.5],[0,0,1,.5]) == .5


def test_caption_uses_the_box_order_and_original_frame():
    boxes = rank([(.5,[.8,.1,.9,.2]),(.4,[.3,.1,.4,.2])], Target("鸟","bird"))
    text = describe(boxes)
    assert "1 号在右上方" in text and "2 号在左上方" in text and "距左 85%" in text
    cropped = rank([(.6,[0,0,.2,.2])], Target("鸟","bird"), [.7,.7,1,1])
    assert "原图右下方" in describe(cropped)


def test_paired_bootstrap_uses_the_question_denominator():
    p = paired([[(True,False)]*3, [(False,True)]])
    assert p == dict(gain=3, loss=1, pp=50., ci=[-100.,100.])


def test_queries_are_distinct_and_groundable():
    prompts = json.loads((EX/"grounding-queries.json").read_bytes())
    assert len(prompts) == 128
    assert all(target(s+"在哪里？") is not None for s in prompts.values())
    assert all(len(s)<20 for s in prompts.values())


def test_expanded_study_recomputes_from_records():
    videos, photos = read_records(EX)
    saved = json.loads((EX/"study-summary.json").read_bytes())
    assert video_summary(videos) == saved["video"]
    assert photo_summary(photos) == saved["location"]
