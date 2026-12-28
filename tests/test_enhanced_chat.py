"""Deterministic tests for the chat upgrades. No CUDA or weights needed."""
from io import BytesIO
import json

import numpy as np
import pytest
from PIL import Image

from vlm_lab.chat_io import messages, unpack
from vlm_lab.keyframes import select
from vlm_lab.studio_io import InvalidMedia, decode_video, positions
from vlm_lab.visual_help import (absolute_box, choose_tool, crop_image, evidence_text,
                                 grounding_request, parse_boxes, read_words, referent,
                                 region_box, relative_hint)


def test_same_duration_different_content():
    t=np.arange(120)/20.
    frames=np.full((120,16,24,3),80,np.uint8)
    flat,_,_=select(t,frames)
    assert len(flat)==4 and flat[0]==0 and flat[-1]==119
    frames[12,4:8,6:11]=250
    burst,stamps,stats=select(t,frames)
    assert 12 in burst and 12 not in positions(t)[0]
    assert len(burst)>len(flat)
    assert stamps==[t[i] for i in burst]
    assert stats["reasons"][burst.index(12)]=="画面突变"
    frames[::2]=240
    ids,_,_=select(t,frames)
    assert len(ids)>len(flat) and ids==sorted(set(ids))


@pytest.mark.parametrize("n",[4,5,6,7,9,14,16,31,81,2000])
def test_real_time_budget_is_even(n):
    rng=np.random.default_rng(7)
    t=np.cumsum(rng.uniform(.005,.019,n))+81.
    frames=rng.integers(256,size=(n,4,5,3),dtype=np.uint8)
    got,times,stats=select(t,frames)
    assert 4<=len(got)<=min(n,16) and not len(got)%2
    assert got[0]==0 and got[-1]==n-1 and got==sorted(set(got))
    assert got==stats["indices"] and len(got)==len(stats["reasons"])==len(stats["changes"])
    assert np.allclose(times,t[got]-t[0])
    assert select(t,frames)[0]==got
    json.dumps(stats,allow_nan=False)


@pytest.mark.parametrize("stamps",[[1,2,3],[1,2,3,3],[1,2,0,3],[0,1,2,61],[0,1,np.nan,4]])
def test_bad_timing(stamps):
    with pytest.raises(InvalidMedia):
        select(stamps,[None]*len(stamps))


def video_bytes(n,flash=None):
    av=pytest.importorskip("av")
    buf=BytesIO()
    with av.open(buf,"w",format="mp4") as out:
        stream=out.add_stream("mpeg4",rate=20)
        stream.width,stream.height,stream.pix_fmt=144,96,"yuv420p"
        for i in range(n):
            img=np.full((96,144,3),45,dtype=np.uint8)
            if i==flash:
                img[35:59,75:103]=[240,225,100]
            frame=av.VideoFrame.from_ndarray(img,format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return buf.getvalue()


def test_encoded_local_pulse_and_legacy_policy():
    data=video_bytes(120,12)
    f8,t8=decode_video(data)
    f,t,a=decode_video(data,adaptive=True)
    assert 12 in a["indices"] and 12/20 in t and 12/20 not in t8
    assert len(f)==len(t) and len(t8)==len(f8)==8
    assert np.asarray(f[t.index(12/20)])[41,80,0]>200
    minimal=video_bytes(4)
    assert len(decode_video(minimal,adaptive=True)[0])==4
    with pytest.raises(InvalidMedia):
        decode_video(minimal)


def test_chat_and_fixed_video_caches_are_separate():
    from vlm_lab.studio import Studio
    class Recorder:
        def switch(self,which):
            return False
        def chat(self,kind,frames,times,digest,turn,emit):
            return dict(count=len(frames))
        def predict(self,kind,frames,times,*args):
            return dict(count=len(frames))
    data=video_bytes(60)
    app=Studio(Recorder())
    def talk(sampling="adaptive"):
        log=[]
        app.chat(data,"video",{"compare":False,"sampling":sampling},log.append)
        return log[-1]["result"]
    a=talk()
    assert a["count"]==4 and not a["sample_hit"] and len(a["thumbs"])==4
    assert talk()["sample_hit"]
    assert not talk("matched")["sample_hit"]
    assert talk("matched")["sample_hit"]
    assert talk("matched")["sampling"]["mode"]=="matched"
    assert not talk("fixed8")["sample_hit"]
    assert talk("fixed8")["count"]==8
    assert not talk()["sample_hit"]
    fixed=app.predict(data,"video","dual","Why?",True)
    assert fixed["count"]==8 and not fixed["decode_hit"]
    assert not talk()["sample_hit"]


def test_sampling_controls_match_experiment():
    data=video_bytes(100,13)
    f,t,a=decode_video(data,sampling="adaptive")
    assert a["mode"]=="adaptive" and 13 in a["indices"]
    for name,k in [("fixed8",8),("matched",len(t))]:
        frames,times,info=decode_video(data,sampling=name)
        base,expected=decode_video(data,uniform_count=k)
        assert times==expected and info["mode"]==name
        assert len(info["indices"])==len(info["reasons"])==k
        assert [frame.tobytes() for frame in base]==[frame.tobytes() for frame in frames]
    with pytest.raises(InvalidMedia):
        decode_video(video_bytes(6),sampling="fixed8")


@pytest.mark.parametrize("mode",["fixed8","matched","adaptive","question","search","timeline","bad",None])
def test_sampling_protocol(mode):
    payload=json.dumps(dict(question="?",history=[],limit=96,compare=False,sampling=mode)).encode()
    if mode in ("fixed8","matched","adaptive","question","search","timeline"):
        assert unpack(payload+b"abc",len(payload),"video")[1]["sampling"]==mode
    else:
        with pytest.raises(InvalidMedia):
            unpack(payload+b"abc",len(payload),"video")
    with pytest.raises(InvalidMedia):
        unpack(payload+b"abc",len(payload),"image")


def unpack_message(**options):
    d=dict(question="这是什么？",history=[],limit=96,compare=False)
    raw=json.dumps({**d,**options},ensure_ascii=False).encode()
    return unpack(raw+b"abc",len(raw),"image")[1]


def test_multiturn_and_explicit_reply():
    a=unpack_message(history=[["问题","回答"]]*10,reply=["物体","烤箱"],subject="烤箱",
                     parent_box=[.2,.3,.65,.98])
    assert a["reply"]==["物体","烤箱"] and len(a["history"])==10
    assert referent("它的门把手在哪儿？",a["subject"])=="烤箱的门把手在哪儿？"
    assert referent("它们在哪里？",a["subject"])=="它们在哪里？"
    assert "门把手" in grounding_request("locate","烤箱门把手在哪里？")
    assert "上部" in relative_hint(a["parent_box"],dict(text="把手",box=[.25,.43,.55,.48]),"烤箱")
    assert not relative_hint(a["parent_box"],dict(text="A",box=[.85,.39,.99,.52]),"烤箱")
    convo=messages("video","然后呢？",a["history"],[0,1,2,3],"引用上一轮")
    assert "4帧" in convo[0]["content"] and convo[-1]["content"].endswith("然后呢？")
    assert "引用上一轮" in convo[-1]["content"]


@pytest.mark.parametrize("opts",[
    {"mode":"unknown"},{"reply":["q"]},{"reply":"这条"},{"subject":"<|image_pad|>"},
    {"parent_box":[.1,.3,.1,.4]},{"roi":[0,0,1,2]},{"roi":[.1,.7,.8,.4]},
    {"roi":[False,0,1,1]},{"roi":[0,.1,1,float("nan")]},{"roi":[0,0,1]},
])
def test_bad_region_and_reply(opts):
    with pytest.raises(InvalidMedia):
        unpack_message(**opts)


def test_grounding_projection_and_rejection():
    roi=[.2,.2,.8,.6]
    boxes=parse_boxes('json [{"bbox_2d":[28,28,84,56],"label":"按钮"}]',(1,4,4),roi)
    assert boxes==[dict(text="按钮",source="model",box=[.35,.3,.65,.4])]
    for s in ['{"bbox_2d":[0,0,999,999],"label":"标签"}',
              '{"label":"X","bbox_2d":[55,20,18,40]}',"{}","",'{bad}']:
        assert not parse_boxes(s,(1,4,4),None)
    image=Image.new("RGB",(400,200))
    crop,view=crop_image(image,region_box(roi))
    assert crop.size==(240,80) and view==roi and absolute_box([0,0,1,1],roi)==roi
    with pytest.raises(InvalidMedia):
        crop_image(image,[.1,.1,.11,.12])


def test_local_reading_positions_and_low_score_filter():
    pytest.importorskip("cv2")
    def read(src,**kw):
        return [([[0,0],[600,0],[600,600],[0,600]],"访客 A1",.95),
                ([[2,2],[3,2],[3,3],[2,3]],"low",.41)],None
    rows=read_words(read,Image.new("RGB",(400,400)),[.25,.25,.75,.75])
    assert len(rows)==1 and rows[0]["box"]==[.25,.25,.5,.5]
    assert "访客 A1" in evidence_text(rows,"访客代码","read")
    assert choose_tool("auto","写着啥",[])=="read"
    assert choose_tool("auto","那下一行呢？",[("屏幕显示的文字","A1")])=="read"
    assert choose_tool("auto","它在哪儿？",[])=="locate"
    assert choose_tool("auto","从左到右讲讲？",[])=="scene"
    assert choose_tool("plain","文字",[])=="plain"

def test_archived_audit_is_consistent():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]/"examples"/"chat"
    clips=json.loads((root/"chat-audit.json").read_bytes())
    rows=json.loads((root/"chat-answers.json").read_bytes())
    boxes=json.loads((root/"chat-location.json").read_bytes())
    assert len(rows)==len(clips["clips"])==20 and len(boxes)==10
    for record,clip in zip(rows,clips["clips"]):
        assert record["video"]==Path(clip["video"]).stem
        assert record["adaptive"]["frames"]==record["matched"]["frames"]==len(clip["indices"])
        assert record["adaptive"]["visual_tokens"]==record["matched"]["visual_tokens"]
        assert record["fixed8"]["frames"]==8
        for method in ("adaptive","fixed8","matched"):
            assert record[method]["hit"]==(record[method]["predicted"]==record["correct"])
    assert sum(r["adaptive"]["hit"] for r in rows)==14
    assert sum(r["matched"]["hit"] for r in rows)==sum(r["fixed8"]["hit"] for r in rows)==13
    assert sum(r["iou"]>=.5 for r in boxes)==5
    assert sum(row["correct"] for row in clips["card"])==9
