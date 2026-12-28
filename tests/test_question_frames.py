import numpy as np
import pytest

from vlm_lab.question_frames import choose, phrase, movement
from vlm_lab.studio_io import InvalidMedia
from vlm_lab.studio import Studio
from vlm_lab.grounding import target
from vlm_lab.instances import resolve
from vlm_lab.visual_help import choose_tool, referent


def test_phrase_does_not_use_options():
    assert phrase("When does 'opening a door' happen?\nA. Later\nB. Now") == "opening a door"
    assert phrase("请问视频里“男人打开车门”是什么时候？") == "男人打开车门"
    assert phrase("哪一段有人跳水？\nA. 结尾\nB. 开头") == "有人跳水"


def test_choice_responds_to_query_and_honors_budget():
    x=np.arange(36)
    left,reasons=choose(-x,x*0)
    right,_=choose(x,x*0)
    assert left!=right
    assert reasons.count("分段匹配")==2
    for keep in (left,right):
        assert keep==sorted(set(keep)) and len(keep)==8
        assert keep[0]<18<=keep[-1]
    assert choose(x*0,x)[0]==list(range(0,36,5))
    for invalid in [x[:7],x*np.nan]:
        with pytest.raises(InvalidMedia):
            choose(invalid,invalid)


def test_cache_is_keyed_by_video_and_selected_indices(monkeypatch):
    from PIL import Image
    from vlm_lab import studio, question_frames
    monkeypatch.setattr(studio,"match_ready",lambda:True)
    calls=[]
    def fake_decode(data,sampling):
        calls.append(data)
        assert sampling=="pool"
        return [Image.new("RGB",(4,3)) for _ in range(36)],list(range(36)),dict(indices=list(range(36)))
    monkeypatch.setattr(studio,"decode_video",fake_decode)
    class Fake:
        def images(self,frames):
            assert np.all(movement(frames)==0)
            return np.arange(36)
        def choose(self,bank,query):
            return choose(bank.vectors*(1 if "起跳" in query else -1),bank.motion)
    monkeypatch.setattr(question_frames,"Matcher",lambda _:Fake())
    app=Studio()
    app.matcher=Fake()
    def ask(file,q):
        return app.question_video(file,file.hex(),dict(question=q),lambda _:None)
    first=ask(b'a',"起跳")
    same=ask(b'a',"起跳")
    other=ask(b'a',"落地")
    changed=ask(b'b',"落地")
    assert first[3]==same[3] and other[3]!=same[3] and changed[3]!=other[3]
    assert first[1]!=other[1] and calls==[b'a',b'b']
    assert not first[2]["bank_hit"] and other[2]["bank_hit"] and not changed[2]["bank_hit"]
    app.clear()
    assert app.bank is None and app.matcher is None


@pytest.mark.parametrize("q,side,n",[
    ("从左往右第二个杯子在哪里？","左",2),("框出从右数第3个杯子","右",3),
    ("最左的杯子在哪儿？","左",1),("最右边的杯子在哪里？","右",1),
    ("最上面的杯子在哪里？","上",1),("左边的杯子在哪里？","左",0)])
def test_ordinal(q,side,n):
    req=target(q)
    assert req and req.ordinal==n and req.side==side and req.phrase==target("杯子在哪里？").phrase


def test_follow_up():
    q="那从左数第二个呢？"
    assert choose_tool("auto",q,[["杯子在哪里？","找到三处。"]])=="locate"
    assert target(referent(q,"杯子")).ordinal==2
    assert referent(q,None)==q
    assert target("从左数第二个人手里的杯子在哪里？") is None


def test_instances_do_not_duplicate_or_invent():
    left,right=[.05,.1,.3,.8],[.65,.1,.90,.8]
    boxes=[(.75,right),(.7,left),(.68,left),(.8,[0.,0.,1.,1.])]
    order=lambda n:target(f"从左数第{n}个杯子在哪里？")
    assert resolve(boxes,[],order(1))[0]["box"]==left
    assert resolve(boxes,[],order(2))[0]["box"]==right
    assert not resolve(boxes,[],order(3))
    assert resolve(boxes,[],order(2),[.5,0.,1.,1.])[0]["box"]==[.825,.1,.95,.8]
    assert not resolve([],[],order(1))


def test_order_skips_low_confidence_distractor_without_reusing_slots():
    from vlm_lab.instances import by_order
    rows=[(.16,[.02,.4,.11,.8]),(.86,[.3,.1,.5,.8]),(.85,[.7,.1,.9,.8])]
    assert by_order(rows,"左")==rows[1:]
    assert by_order(rows,"右")[:2]==rows[1:][::-1]
    for side in "左右上下":
        result=by_order(rows,side)
        assert len(set(tuple(b) for s,b in result))==len(result)


def test_zone_follow_up_is_not_an_ordinal():
    q="那右上角那个呢？"
    assert choose_tool("auto",q,[["网球拍在哪里？","找到两处"]])=="locate"
    req=target(referent(q,"网球拍"))
    assert req.zone==(2,0) and not req.ordinal
    a,b=[.73,.11,.93,.25],[.62,.71,.88,.99]
    assert resolve([(.80,b),(.50,a)],[],req)[0]["box"]==a


def test_search_and_answer_have_independent_indices(monkeypatch):
    from PIL import Image
    from vlm_lab import studio
    monkeypatch.setattr(studio,"match_ready",lambda:True)
    class Runner:
        def switch(self,which):
            return False
        def chat(self,kind,frames,times,digest,turn,emit):
            return dict(times=times)
    class Matcher:
        def images(self,frames):
            return np.arange(len(frames))
        def choose(self,bank,q):
            return choose(bank.vectors,bank.motion)
    def fake(data,sampling,progress=None):
        indices=list(range(36)) if sampling=="pool" else list(range(0,36,5))
        return [Image.new("RGB",(4,3)) for i in indices],indices,dict(indices=indices,mode=sampling)
    monkeypatch.setattr(studio,"decode_video",fake)
    app=Studio(Runner())
    app.matcher=Matcher()
    def ask(mode):
        events=[]
        app.chat(b"clip","video",dict(sampling=mode,question="跳跃",compare=False),events.append)
        return events[-1]["result"]
    result=ask("search")
    assert result["times"]!=result["sampling"]["matches"]["times"]
    assert len(result["match_thumbs"])==8
    assert result["sampling"]["matches"]["times"]==ask("question")["times"]
    assert ask("search")["sampling"]["matches"]["bank_hit"]
    baseline=ask("fixed8")
    assert "matches" not in baseline["sampling"] and baseline["times"]==result["times"]
