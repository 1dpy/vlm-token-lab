from pathlib import Path
import json
import numpy as np
import pytest
from PIL import Image,ImageDraw

from vlm_lab.action_rank import refine,train
from vlm_lab.tracking import heading,track
from vlm_lab.movement import resolve,estimate,anchors
from vlm_lab.subject_track import movement,subject
from vlm_lab.direction_results import baseline_code,correct
from vlm_lab.sealed_video import prompt


def clip():
    result=[]
    for j in range(6):
        im=Image.new("RGB",(220,160),"white")
        d=ImageDraw.Draw(im)
        x,y=15+j*28,20+j*16
        d.ellipse((x,y,x+20,y+20),fill="#15a113")
        d.ellipse((125,20,145,40),fill="red")
        result.append(im)
    return result


def test_change_question_without_changing_clip():
    media=clip()
    q="绿色小球往哪个方向移动？"
    assert resolve(media,q)["value"]==2
    assert resolve(media[::-1],q)["value"]==4
    assert resolve(media,"红色球往哪边移动？")["value"]==0
    assert len(resolve(media,q)["points"])==3
    assert resolve(media,"绿色小球和红色球往哪边移动？") is None


@pytest.mark.parametrize("q",["绿色球往哪里走，为什么？","绿色球往哪边走，后来碰了谁？","绿色球是什么颜色？",
                              "绿色球往哪个方向移动了几次？","绿色球的速度什么方向？","哪一个球静止？"])
def test_no_partial_answer(q):
    assert track(clip(),q) is None


def test_heading_and_midpoint():
    assert heading(0.,0.,.2)==0 and heading(-.4,0,.1)==7
    assert heading(.25,-.11,.12)==1
    assert anchors([[0,0,0],[1,.49,0],[2,.9,0],[3,.95,0],[4,1,0]])[1][0]==1


def test_pan_sign_is_opposite_background():
    obs=np.tile(np.array([3.,.1,3.,0.,.95,0.,0.,24]),(6,1))
    assert estimate(obs,"镜头向哪一侧平移？",6)==(7,"camera")
    assert estimate(obs,"这个人往哪个方向走？",6) is None
    assert estimate(obs,"以他自己为准往哪跳？",6) is None
    obs[:,6]=.02
    assert estimate(obs,"镜头与物体距离怎么变化？",6)==(11,"zoom")


def test_slope_direction_and_rejection():
    q="篮球往哪个方向移动？"
    assert subject(q).phrase=="basketball"
    seq=[[k,[[.8,[k*.12,.3,k*.12+.2,.5]]]] for k in range(7)]
    assert movement(seq,q)["value"]==5
    assert movement([[k,seq[6-k][1]] for k in range(7)],q)["value"]==7
    assert movement([[k,[]] for k in range(7)],q) is None
    assert subject("以他自己为准，男子跳向哪一侧？") is None


def test_reference_granularity():
    assert baseline_code("绿色球从左上角往右下角移动。")==2
    assert baseline_code("静止。")==0
    assert not correct(dict(split="test",target=2),5)
    assert correct(dict(split="natural",target=5),2)
    assert not correct(dict(split="natural",target=7),2)


def test_geometry_and_training_firewall():
    b=[.1,.1,.5,.7]
    far=[.7,.3,.9,.6]
    vote=[.12,.12,.51,.7]
    out=refine(b,[],dict(detected=[(.8,far),(.6,vote)],action=[]))
    assert np.allclose(out,np.mean([b,vote],axis=0))
    with pytest.raises(ValueError):
        train([dict(split="fresh")])


def test_option_order_no_label():
    assert prompt("?",["walk","run","turn"],1)=="?\nA. run\nB. turn\nC. walk"


@pytest.mark.parametrize("n",[3,4])
def test_aligned_means_cancel_a_fixed_letter_bias(n):
    from vlm_lab.position_check import aligned
    score=np.arange(n,dtype=float)
    bias=np.zeros(n)
    bias[0]=10.
    rows=[np.roll(score,-k)+bias for k in range(n)]
    assert all(np.argmax(row)==0 for row in rows)
    assert np.allclose(aligned(rows),score+10/n)
    with pytest.raises(ValueError):
        aligned(rows[:-1])


def test_archived_video_controls():
    from vlm_lab.sealed_results import load,check
    summary=check(load("prior"),load("image"),load("video"))
    assert summary["previous_sources"]==952
    assert summary["video"]["k176"]["rotated"]==281
    assert summary["images"]["different_sequences"]==0
    old=load("prior")
    fresh=load("image")
    fresh[0]["sha256"]=old[0][1]
    with pytest.raises(AssertionError):
        check(old,fresh,load("video"))


def test_trajectory_does_not_override_model_comparisons(monkeypatch):
    from vlm_lab.studio import Studio
    class Dummy:
        def switch(self,kind):
            return False
        def chat(self,*args):
            return dict(model="control")
    studio=Studio(Dummy())
    media=clip()
    monkeypatch.setattr("vlm_lab.studio.decode_video",lambda *a,**k:(media,list(range(6)),
                        dict(indices=list(range(6)),mode="adaptive")))
    def run(compare,reply=None):
        events=[]
        studio.chat(b"fake","video",dict(question="绿色小球往哪个方向移动？",compare=compare,history=[],
                                            sampling="story",reply=reply),events.append)
        return events[-1]["result"]
    assert run(False)["full"]["source"]=="trajectory"
    assert run(True)["model"]=="control"
    assert run(False,["刚才呢？","向上"])["model"]=="control"
