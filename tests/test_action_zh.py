"""Action re-ranking, chronology, and the boundaries between test and calibration data."""
import json

import numpy as np
import pytest
from PIL import Image

from vlm_lab.attributes import description
from vlm_lab.chat_io import unpack
from vlm_lab.flow import evidence, hint, camera_note
from vlm_lab.person import (choices, contact, fit, posture, protect_whole, render, shortlist)
from vlm_lab.story import panel, pick, policy, prepare_views
from vlm_lab.studio_io import InvalidMedia
from vlm_lab.zh_cases import FOLLOW,questions

@pytest.mark.parametrize("query,activity",[
    ("正在行走的男人在哪里？","walking"),("框出举手的女孩","raising a hand"),
    ("拿着手机的男孩在哪里？","holding a cell phone"),("挥手的女士在哪里？","waving"),
    ("走路的人在哪里？","walking"),("坐着的那个男人在哪里？","sitting")])
def test_action_wording(query,activity):
    assert description(query).activity==activity


@pytest.mark.parametrize("split",["new","check","test",""])
def test_no_new_image_calibration(split):
    with pytest.raises(ValueError):
        fit([dict(split=split)])


def test_nested_hands_do_not_automatically_replace_the_owner():
    boxes=[[0,0,1,1],[.1,.2,.4,.7],[.6,0,.99,.60]]
    items=[(.9,[.23,.36,.30,.4])]
    assert protect_whole(boxes,"holding a phone",items)==[1]
    assert not protect_whole(boxes,"standing",items)
    assert not protect_whole(boxes,"holding a phone",[])
    x=np.zeros((3,5))
    x[1,3]=.75
    coef=np.ones(5)
    assert shortlist(boxes,x,coef)[0]==1
    assert shortlist(boxes,x,coef,[1])[0]==0
    assert shortlist(boxes,x,coef,activity="smiling")[0]==0
    assert shortlist(boxes,x,coef,activity="sitting")[0]==0
    x[1,2]=.4
    assert shortlist(boxes,x,coef,activity="sitting")[0]==1


def test_joint_visibility_and_crop_coordinates(monkeypatch):
    blank=[0.,0.,0.]
    points=[blank]*17
    b=[.1,.1,.7,.9]
    person=dict(confidence=.91,box=b,points=points)
    assert posture(person,"sitting")==0.
    points[11],points[13],points[15]=[.2,.4,4.],[.6,.4,4.],[.6,.8,4.]
    assert posture(person,"sitting")>posture(person,"standing")
    assert posture(person,"talking")==0.
    roi=[.25,.5,.75,1.]
    detail=dict(observations=[],local=b,objects=[])
    monkeypatch.setattr("vlm_lab.person.weights",lambda:np.zeros(5))
    result=render([],[],description("坐着的男人在哪里？"),[person],detail,roi)
    assert result[0]["box"]==[.3,.55,.6,.95]
    assert result[0]["action"]["lines"]==[[.35,.7,.55,.7],[.55,.7,.55,.9]]
    points[9]=[.4,.5,4.]
    assert contact(b,person,[(.8,[.3,.4,.5,.6])],"holding a cup")>.8
    assert contact(b,person,[(.8,[.8,.9,1.,1.])],"holding a cup")<.2
    assert not choices(None,[],dict(local=None,observations=[]),"sitting")[0]


@pytest.mark.parametrize("q,route",[
    ("他先做了什么，后来呢？","strip"),("鸟朝哪个方向飞？","motion"),
    ("镜头与小猫的距离怎么变？","motion"),("他衣服是什么颜色？","base"),
    ("她最后一共跳了几次？","base"),("什么时候往右转？","base"),
    ("房间的亮度有什么变化？","strip")])
def test_video_policy(q,route):
    assert policy(q)==route


@pytest.mark.parametrize("n",[4,6,8,12,16])
def test_storyboard_preserves_order_without_duplicates(n):
    t=(np.arange(n,dtype=float)**2).tolist()
    ids=pick(t)
    assert len(ids)==min(6,n) and ids==sorted(set(ids)) and ids[0]==0 and ids[-1]==n-1
    frames=[Image.new("RGB",(64,32),(i,0,0)) for i in range(n)]
    image,rows,cols=panel(frames,ids)
    w,h=image.width//cols,image.height//rows
    assert [image.getpixel((w*(k%cols)+w//2,h*(k//cols)+h//2))[0] for k in range(len(ids))]==ids
    kind,views,ts,guide=prepare_views(frames,t,"画面先后有什么变化？","strip")
    assert kind=="image" and len(views)==1 and ts==[0.] and f"{t[-1]:.2f}" in guide
    assert prepare_views(frames,t,"这是什么颜色？","strip")==("video",frames,t,"")


def test_flow_abstains_and_distinguishes_background_from_camera():
    assert evidence(np.zeros((4,8)),"相机往哪边平移？")==""
    z=np.zeros((4,8))
    z[:,0]=-3
    assert "向左" in evidence(z,"相机往哪边平移？")
    z[:,6]=.06
    assert "接近" in evidence(z,"镜头与人的距离怎么变？")
    z[:,6]=[-.06,.06,-.06,.06]
    assert "接近" not in evidence(z,"镜头与人的距离怎么变？")
    assert "越大越亮" in hint([Image.new("L",(16,16),i) for i in (255,0)],"亮度如何变化？","change")
    with pytest.raises(ValueError):
        pick([0.,1.,1.,3.])


def test_camera_note_uses_only_matching_viewpoint_and_does_not_conflate_pan_and_zoom():
    q="相机往哪边平移？"
    clue="光流估计为“背景大致向左移动，相机平移方向通常相反”。"
    assert "更可能向右平移" in camera_note(q,clue,"向左移动")
    assert not camera_note(q,clue,"相机向右")
    assert not camera_note("小猫往哪边走？",clue,"向左移动")
    assert not camera_note(q,"","向左移动")
    expansion="光流估计为“画面纹理向外扩张”。"
    assert "拉近" in camera_note("与镜头的距离怎么变？",expansion,"向右移动")
    assert not camera_note("镜头怎么动？",expansion,"镜头靠近")


def test_story_cache_does_not_confuse_video_and_image(monkeypatch):
    from vlm_lab.studio import Studio
    stamps=list(range(10))
    frames=[Image.new("RGB",(12,12),(i,0,0)) for i in stamps]
    def decode(data,sampling,progress):
        assert sampling=="adaptive"
        return frames,stamps,dict(mode=sampling,indices=stamps,reasons=stamps,changes=stamps)
    monkeypatch.setattr("vlm_lab.studio.decode_video",decode)
    class Recorder:
        def switch(self,kind):
            return False
        def chat(self,kind,pictures,times,digest,turn,emit):
            return dict(digest=digest,method=turn.get("story_mode"),times=times)
    studio=Studio(Recorder())
    def ask(q,compare=False):
        meta=dict(question=q,compare=compare,limit=96,sampling="story",history=[])
        data=json.dumps(meta).encode()
        blob,turn=unpack(data+b"video",len(data),"video")
        events=[]
        studio.chat(blob,"video",turn,events.append)
        return events[-1]["result"]
    a=ask("先出现了什么，后来呢？")
    b=ask("天空什么颜色？")
    c=ask("人往哪个方向走？")
    d=ask("先出现了什么，后来呢？",True)
    assert a["digest"]!=b["digest"]==d["digest"]==c["digest"]
    assert a["method"]=="strip" and c["method"]=="motion"
    assert b["method"] is None and d["method"] is None
    assert len(a["thumbs"])==6 and a["times"]==a["sampling"]["indices"]==a["sampling"]["changes"]
    assert len(d["photos"])==10 and b["sample_hit"] and len(b["thumbs"])==10
    bad=json.dumps(dict(question="a",history=[],limit=96,sampling="story",compare=False,story_mode="strip")).encode()
    with pytest.raises(InvalidMedia):
        unpack(bad+b"b",len(bad),"video")


def test_chinese_tasks_have_no_multiple_choice_options():
    q=questions()
    assert len(q)==136 and len(FOLLOW)==25
    assert all("A." not in s and "B." not in s for s in [*q.values(),*FOLLOW.values()])


def test_secondary_review_does_not_duplicate_or_replace_original():
    from vlm_lab.zh_results import check_review
    first=dict(code="a",sha="example",grade=1)
    second=dict(first,grade=2)
    result=check_review([first,first],[second])
    assert result["distinct"]==result["reviewed"]==1
    assert result["same_complete"]==0 and first["grade"]==1
    for other in ([],[second,second],[dict(second,sha="different")],[dict(second,grade=3)]):
        with pytest.raises(ValueError):
            check_review([first],other)
