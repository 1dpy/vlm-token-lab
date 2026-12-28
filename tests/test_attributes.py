import numpy as np
import pytest
from PIL import Image

from vlm_lab.attributes import description
from vlm_lab.grounding import target
from vlm_lab.visual_help import choose_tool, referent
from vlm_lab.zoom import proposals, color_ratio, remap, candidates, reconcile, locate
from vlm_lab.timeline import timeline
from vlm_lab.time_vote import (features, fit, temporal_inputs, decide, option_order, asks_interval,
                               render_answer)
from vlm_lab.studio_io import InvalidMedia


@pytest.mark.parametrize("q,phrase",[
    ("帮我框出戴红色帽子的男孩","boy wearing red hat"),
    ("左上角的蓝色汽车在哪里？","blue car"),
    ("拿着雨伞的女人在哪里？","woman holding an umbrella"),
    ("请帮我定位穿白色上衣、正在跑步的那个人","person wearing white top running"),
    ("骑着自行车的女孩在哪里？","girl riding a bicycle"),
    ("走路的那位男士在什么位置？","man walking"),
    ("戴着头盔的运动员在哪里？","athlete wearing helmet"),
    ("帮我找到穿蓝色牛仔裤的女生","girl wearing blue jeans"),
    ("请圈出拿着红色球拍的男子","man holding a red racket"),
])
def test_attribute_phrase(q,phrase):
    d=description(q)
    assert d and d.phrase==phrase
    assert choose_tool("auto",q,[])=="locate"


@pytest.mark.parametrize("q",["红绿灯在哪里？","穿红衣服的人旁边的男人在哪里？",
                              "穿蓝衣服的人是谁？","从左数第二个杯子在哪里？","正在打电话的人背后的灯在哪儿？"])
def test_unknown_relations_are_not_removed(q):
    assert not description(q)


@pytest.mark.parametrize("q,subject,expected",[("穿蓝色的那个呢？","人","person wearing blue top"),
    ("那红色那个呢？","汽车","red car"),("那站着的呢？","女人","woman standing"),
    ("拿着手机的那个呢？","男孩","boy holding a cell phone")])
def test_attribute_reference(q,subject,expected):
    assert choose_tool("auto",q,[("q","a")])=="locate"
    assert description(referent(q,subject)).phrase==expected
    assert referent(q,None)==q


def test_tile_remapping_clipped_edges_and_outer_crop():
    assert remap([(.6,[0.,.1,.4,.8])],[.2,.1,.8,.9])==[]
    assert remap([(.6,[0.,.1,.4,.8])],[0.,.1,.8,.9])==[(.6,[0.,.18,.32,.74])]
    im=Image.new("RGB",(400,240),"blue")
    class Detector:
        def detect(self,frame,req):
            return [(.8,[.1,.1,.3,.3])]
    pools=proposals(Detector(),im,target("汽车在哪里？"),full=[],exhaustive=True)
    assert len(pools["views"])==4
    assert len(candidates(pools))==4
    desc=description("蓝色的汽车在哪里？")
    box=locate(im,pools,desc,None,{},[.5,.2,1.,.6])[0]
    assert .5<=box["box"][0]<box["box"][2]<=1.
    assert .2<=box["box"][1]<box["box"][3]<=.6
    assert all(t[0]>=.5 and t[3]<=.6 for t in box["windows"])


def test_shirt_color_is_not_pants_color():
    im=Image.new("RGB",(48,64),"red")
    im.paste("blue",(0,37,48,64))
    assert color_ratio(im,"red","shirt")>.95
    assert color_ratio(im,"blue","pants")>.65
    assert color_ratio(im,"blue","shirt")==0.


def test_reconcile_has_one_primary():
    a={"box":[0.,0.,.2,.4]}
    b=dict(a,noun="球",windows=[],evidence={})
    assert len(reconcile([a],[b]))==1
    other=dict(b,box=[.6,.6,.8,.8])
    boxes=reconcile([a],[other])
    assert len(boxes)==2 and boxes[0]["box"]==a["box"]
    assert reconcile([],[other])==[other]


def test_clock_samples_and_time_evidence():
    for n in (8,9,16,35,36):
        t=np.linspace(0,8,n)
        plan=timeline(t,t,t)
        assert plan["picks"]==sorted(set(plan["picks"])) and len(plan["picks"])==8
        assert plan["picks"][0]==0 and plan["picks"][-1]==n-1
        assert all(len(set(part)&set(plan["picks"]))==2 for part in np.array_split(np.arange(n),4))
        assert plan["peak"]==2
        assert timeline(t*0,t,t)["peak"] is None
        assert temporal_inputs(t,t,t)["bands"][2][0]>0
    with pytest.raises(InvalidMedia):
        timeline(t,t,t[::-1])
    with pytest.raises(ValueError):
        temporal_inputs(t,t*float("nan"),t)


def test_time_order_independent_of_option_letters():
    q="When did he sit down?\nB. At the end of the video.\nA. Throughout the entire video.\nC. In the middle.\nD. At the beginning."
    assert option_order(q)==("D","C","B","A") and asks_interval(q)
    assert render_answer(q,2,30)=="B"
    assert "10.0 到 20.0" in render_answer("哪段有人开门？",1,30)
    assert asks_interval("穿蓝衣服的人什么时候坐下？")
    for q in ("什么时候开始，到第几秒结束？","谁在开头进门？","请描述视频。","为什么他走了？",
              "When was this?\nA. morning\nB. evening","动作持续了多久？"):
        assert not asks_interval(q)


def test_vote_shares_weights_across_local_segments():
    labels=np.repeat(np.arange(3),12)
    t=np.arange(36)
    data=[(temporal_inputs((labels==c)*.04,t*0,t),c,c) for c in range(3)]
    data.append((temporal_inputs(t*0,t*0,t),3,3))
    w=fit(data)
    assert np.shape(w)==(7,)
    assert [decide(x,v,w) for x,v,y in data]==list(range(4))
    assert features(data[0][0],None).shape==(4,7)


def test_swap_both_orders_must_favor_local():
    a={"box":[.1,.1,.4,.5],"text":"杯子"}
    b={"box":[.55,.1,.8,.5],"text":"杯子","evidence":{},"windows":[],"noun":"杯子"}
    for values in ([1,-1],[-1,1],[0,1],None):
        assert reconcile([a],[b],values)[0]["box"]==a["box"]
    assert reconcile([a],[b],[.2,1])[0]["box"]==b["box"]


def test_object_association_respects_crop_and_misses():
    from vlm_lab.interaction import request,link,explain
    d=description("拿着球拍的男人在哪里？")
    b=[.25,.2,.6,.9]
    assert request(d).phrase=="racket"
    assert not request(description("穿黑色上衣的男人在哪里？"))
    assert not link(b,[(.9,[.9,.01,1.,.12])],d)
    related=[.4,.3,.52,.65]
    assert link(b,[(.85,related)],d)==related
    assert explain([{"box":[.625,.2,.8,.9]}],[(.85,related)],d,[.5,0,1,1])[0]["related"]==[.7,.3,.76,.65]


def test_time_readout_dev_only_and_semantic_option_order():
    from vlm_lab.time_vote import weights
    from vlm_lab.question_frames import phrase
    assert not asks_interval("视频开头和结尾的背景有什么区别？")
    assert phrase("When does he leave?\nB. At the beginning\nA. At the end")==phrase("When does he leave?")=="when does he leave"
    assert len(weights())==7 and np.isfinite(weights()).all()
