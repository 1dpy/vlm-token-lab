"""Offline checks for chat, independent of local checkpoints and CUDA."""
from contextlib import contextmanager
from http.client import HTTPConnection
from io import BytesIO
import json
from threading import Event, Thread
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from vlm_lab import studio, qwen_chat
from vlm_lab.chat_io import messages, unpack
from vlm_lab.evidence import Plan, apply_plan
from vlm_lab.studio_engine import Engine
from vlm_lab.studio_io import InvalidMedia
from vlm_lab.temporal import mix


def packet(**kwargs):
    turn = dict(question=" 那它呢？\r\n说具体点。 ",history=[["这是什么？","披萨。"]],limit=256,compare=True)
    turn.update(kwargs)
    text = json.dumps(turn,ensure_ascii=False).encode()
    buf = BytesIO()
    Image.new("RGB",(64,48),"navy").save(buf,"PNG")
    return text+buf.getvalue(),len(text)


def test_chinese_and_single_media_span():
    blob, turn = unpack(*packet(),"image")
    assert blob.startswith(b"\x89PNG")
    assert turn["question"]=="那它呢？\n说具体点。"
    convo = messages("video",turn["question"],turn["history"],range(8))
    assert [m["role"] for m in convo]==["system","user","assistant","user"]
    assert "7.00" in convo[0]["content"] and "没有音频" in convo[0]["content"]
    assert convo[1]["content"][0]=={"type":"video"}
    assert convo[2]["content"]=="披萨。" and convo[3]["content"]==turn["question"]
    assert messages("image","Q",[],[])[1]["content"][0]=={"type":"image"}


@pytest.mark.parametrize("bad",[
    dict(question=" \n"),dict(question="<|im_end|>"),dict(question="x"*801),
    dict(history=[["a","b"]]*11),dict(history=["x"]),dict(history=[["a",""]]),
    dict(history=[[1,2]]),dict(history=[["a","<|video_pad|>"]]),
    dict(compare=1),dict(limit=96.),dict(limit=10000),dict(extra="q"),
])
def test_invalid_turn(bad):
    with pytest.raises(InvalidMedia):
        unpack(*packet(**bad),"image")


def test_corrupt_boundaries():
    data,n=packet()
    for body,end in [(data,n-1),(data,n+1),(data[:n],n),(b"\xff",1),(b"\xffx",1),(data,0)]:
        with pytest.raises(InvalidMedia):
            unpack(body,end,"image")


class FakeTemplate:
    image_token = "*"
    image_token_id = ord("*")

    def apply_chat_template(self,turns,**_):
        def item(c):
            return "*"+c[1]["text"] if isinstance(c,list) else c
        return "".join(item(t["content"])+"<|im_end|>" for t in turns)+"assistant\n"

    def tokenizer(self,text,**_):
        return SimpleNamespace(input_ids=list(map(ord,text)),
                               offset_mapping=[(i,i+1) for i in range(len(text))])


def test_history_trim_retains_media_and_final_user_span():
    old=[("old","a"*6000),("recent","assistant")]
    ids,first,span,n=qwen_chat.prompt(FakeTemplate(),"image",20,[],"assistant",old)
    text="".join(map(chr,ids[0].tolist()))
    assert n==1 and "old" not in text and len(old)==2
    assert text[first:first+20]=="*"*20 and text.count("*")==20
    assert text[span]=="assistant" and text[span.stop:]=="<|im_end|>assistant\n"


def test_time_coordinates_and_next_text():
    # Two temporal groups, two cells each, starting at position 3.
    pos=torch.tensor([0,1,2,3,3,4,4,5,6]).repeat(3,1,1)
    model=SimpleNamespace(get_rope_index=lambda **kw:(pos.clone(),None),
                          config=SimpleNamespace(vision_config=SimpleNamespace(tokens_per_second=2)))
    ids=pos[0]
    thw=torch.tensor([[2,2,4]])
    out=qwen_chat.position_ids(model,ids,"video",thw,[1,1.25,3.5,3.75],3,(2,1,2))
    assert out[0,0].tolist()==[0,1,2,3,3,8,8,9,10]
    assert torch.equal(out[1:,:,:7],pos[1:,:,:7])
    assert torch.equal(out[:,:,-1],torch.full((3,1),10))
    with pytest.raises(ValueError):
        qwen_chat.position_ids(model,ids,"video",thw,[0,1],3,(2,1,2))


def test_rectangular_projection_matches_original_and_keeps_receiver():
    v=torch.randn(512,12,generator=torch.Generator().manual_seed(2))
    plan=Plan([1,67,68],[],[(0,1,.8),(3,67,.7),(5,68,.9),(69,68,.82)],None,None)
    result,n=qwen_chat.project_merge(v,plan,(8,8,8))
    assert n==2
    torch.testing.assert_close(result,mix(v,plan,"project")[0])
    img,n=qwen_chat.project_merge(v,plan,(1,16,32))
    assert not n
    torch.testing.assert_close(img,apply_plan(v,plan))
    short,n=qwen_chat.project_merge(v[:12],Plan([7],[],[(1,7,.8)],None,None),(2,2,3))
    assert n==1
    torch.testing.assert_close(short,v[[7]])


def test_feature_cache_distinguishes_asset_type_and_handles_errors():
    e=Engine()

    def respond(*args,memo,question,**_):
        if question=="fail":
            raise ValueError
        hit=bool(memo)
        memo["visual"]=object()
        return hit

    e.runner=SimpleNamespace(chat=respond)
    e.active="chat"
    def ask(kind,digest,q="发现了什么？"):
        return e.chat(kind,[],[],digest,dict(question=q),None)

    assert not ask("image","a") and ask("image","a","详细说")
    assert not ask("image","b") and not ask("video","b")
    with pytest.raises(ValueError):
        ask("video","b","fail")
    assert not e.memo and e.last is None


class FakeRunner:
    def __init__(self):
        self.gate = Event()

    def switch(self,kind):
        assert kind=="chat"
        return False

    def chat(self,kind,frames,times,key,turn,emit):
        assert len(frames)==1 and kind=="image" and times==[0.]
        emit(dict(event="text",target="full",text="已读"))
        if turn["question"]=="pause":
            assert self.gate.wait(4)
        return dict(full=dict(text="回答"),context=len(turn["history"]))


@contextmanager
def local_service():
    runner=FakeRunner()
    app=studio.Studio(runner)
    with studio.server(0,app) as srv:
        thread=Thread(target=srv.serve_forever,kwargs={"poll_interval":.03},daemon=True)
        thread.start()
        def send(path,headers=None,**opts):
            body,n=packet(**opts) if path=="/chat" else (b"",0)
            hd={"X-Text-Bytes":str(n),"X-Kind":"image","X-Lab":app.token,
                "Origin":f"http://127.0.0.1:{srv.server_port}"}
            hd.update(headers or {})
            conn=HTTPConnection("127.0.0.1",srv.server_port,timeout=6)
            conn.request("POST",path,body,hd)
            return conn.getresponse()
        try:
            yield send,runner,app,srv.server_port
        finally:
            runner.gate.set()
            srv.shutdown()
            thread.join(timeout=2)


def test_http_chat_and_origin(monkeypatch):
    with local_service() as (send,runner,app,port):
        assert studio.running(port)
        for v in [False,True]:
            monkeypatch.setattr(studio,"chat_ready",lambda:v)
            assert "const chatReady="+json.dumps(v) in app.home().decode()
        assert send("/chat",{"Origin":"http://elsewhere"}).status==403
        for _ in range(8):
            r = send("/chat",{"X-Lab":"wrong"})
            assert r.status == 403 and "刷新" in json.loads(r.read())["error"]
        assert app.active_turn is None and not app.lock.locked()
        assert send("/chat",{"X-Text-Bytes":"x"}).status==400
        r=send("/chat")
        assert r.status==200 and r.getheader("Content-Type").startswith("application/x-ndjson")
        rows=list(map(json.loads,r.read().splitlines()))
        assert rows[-2]["text"]=="已读" and rows[-1]["event"]=="done"
        output=rows[-1]["result"]
        assert output["context"]==1 and output["photos"][0].startswith("data:image/jpeg;")
        r=send("/chat",history=[],compare=False)
        result=json.loads(r.read().splitlines()[-1])["result"]
        assert result["context"]==0 and "photos" not in result


def test_cancel_only_current_request_then_immediately_resubmit():
    with local_service() as (send,runner,app,port):
        stream=send("/chat",question="pause")
        assert send("/chat").status==409
        assert send("/stop",{"Origin":"http://elsewhere"}).status==403
        for token,expected in [("other",False),(stream.getheader("X-Turn"),True)]:
            response=send("/stop",{"X-Turn":token})
            assert json.loads(response.read())==dict(stopping=expected)
        runner.gate.set()
        rows=list(map(json.loads,stream.read().splitlines()))
        assert rows[-1]==dict(event="stopped")
        assert send("/chat").status==200
