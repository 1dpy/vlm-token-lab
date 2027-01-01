"""App regression tests. The index and HTTP routes are real, embeddings are fixtures."""
from http.client import HTTPConnection
from pathlib import Path
import json
import threading
import time

import numpy as np
from PIL import Image
import pytest

from vlm_lab import library, library_http, studio
from vlm_lab.studio_io import InvalidMedia


class TinyEncoder:
    def __init__(self):
        self.calls = 0
        self.text_count = 0

    def images(self, images):
        self.calls += len(images)
        return np.array([im.getpixel((0,0)) for im in images],dtype=np.float32)/255

    def texts(self, texts):
        self.text_count += 1
        return np.array([[1,0,0]],np.float32)


def image(path, color="red"):
    Image.new("RGB",(25,30),color).save(path)


@pytest.fixture
def instance(tmp_path):
    app=studio.Studio()
    app.matcher=TinyEncoder()
    app.library.index=library.Index(tmp_path/"index")
    return app


def build(app, kind, path, progress=lambda **kw:None):
    lib=app.library
    return lib.index.build(kind,path,lib.encoder,lib.stop,progress)


def test_incremental_and_persistence(instance,tmp_path):
    root=tmp_path/"相册"
    (root/"子目录").mkdir(parents=True)
    one=root/"1.jpg"
    image(one,"green")
    two=root/"子目录"/"2.png"
    image(two)
    (root/"坏图.jpg").write_bytes(b"broken")
    (root/"not-an-image.json").write_text("{}")
    lib=instance.library
    assert build(instance,"album",root)==dict(encoded=2,skipped=1,reused=0,removed=0)
    assert build(instance,"album",root)["reused"]==2
    results=lib.search("红色","album","",0)
    assert results["total"]==1  # The unrelated green photo is below the album cutoff.
    assert lib.search("","album","",0)["total"]==2
    assert Path(results["items"][0]["name"]).name=="2.png"
    assert lib.search("红色","video","",0)["total"]==0
    assert instance.matcher.text_count==1
    stored=library.Index(tmp_path/"index")
    hit=stored.rank()[0]
    assert stored.item(hit["id"])[0]==one
    assert stored.preview(hit["id"])[:2]==b"\xff\xd8"
    one.write_bytes(b"replaced")
    with pytest.raises(InvalidMedia):
        stored.item(hit["id"])
    one.unlink()
    image(root/"3.jpg")
    report=build(instance,"album",root)
    assert report==dict(encoded=1,skipped=1,reused=1,removed=1)
    assert instance.matcher.calls==3
    with pytest.raises(InvalidMedia):
        build(instance,"album",root/"子目录")
    lib.index.remove(hit["src"])
    assert two.is_file() and not lib.index.rank()
    with pytest.raises(InvalidMedia):
        lib.index.preview(hit["id"])


def test_rollback(instance,tmp_path):
    root=tmp_path/"photos"
    root.mkdir()
    image(root/"one.png")
    build(instance,"album",root)
    index=instance.library.index
    before=index.rank()
    image(root/"two.png")
    def interrupt(**fields):
        if fields.get("position"):
            instance.library.stop.set()
    with pytest.raises(library.Cancelled):
        build(instance,"album",root,interrupt)
    assert library.Index(index.path.parent).rank()==before


@pytest.mark.parametrize("q,expected",[
    ("帮我找一下在河边喝水的大象的画面","在河边喝水的大象"),
    ("我想看海边冲浪的人","海边冲浪的人"),
    ("请问下雪了吗","下雪了"),
    ("蓝色的伞","蓝色的伞"),
    ("", ""),
])
def test_wrappers(q,expected):
    assert library.query_text(q)==expected


def test_intervals_repeat_and_boundaries():
    t=np.arange(90)
    s=np.zeros(90)
    s[15:21]=.8
    s[-4:]=.95
    out=library.intervals(t,s,89.5)
    assert out[0][0]>=86 and out[0][3]==89.5
    assert out[1][2]<15<=out[1][0]<21<=out[1][3]+.1
    assert len({i for i,_,l,r in out if 15<=i<21})==1
    assert all(0<=l<=i<=r<=89.5 for i,_,l,r in out)
    assert library.intervals([],[],0)==[]
    assert library.intervals([0],[.3],.25)[0][2:]==(0,.25)


def test_real_video_decode(instance,tmp_path):
    av=pytest.importorskip("av")
    path=tmp_path/"本地视频.mp4"
    with av.open(str(path),"w") as out:
        stream=out.add_stream("mpeg4",rate=5)
        stream.width=64
        stream.height=48
        for i in range(336):
            img=Image.new("RGB",(64,48),"red" if i>=310 else "blue")
            out.mux(stream.encode(av.VideoFrame.from_image(img)))
        out.mux(stream.encode())
    assert build(instance,"video",path)["encoded"]==68
    assert build(instance,"video",path)["reused"]==1
    hit=instance.library.search("红色","video","",0)["items"][0]
    strip=instance.library.action(dict(action="neighbors",id=hit["id"]))
    assert hit["point"] in [f["point"] for f in strip]
    assert all(abs(f["point"]-hit["point"])<=12 for f in strip)
    assert 62<=hit["point"]<=hit["end"]<=67.21 and 60<hit["start"]<=hit["point"]


@pytest.mark.parametrize("header,expected",[
    ("bytes=-3",(7,9)),("bytes=5-",(5,9)),("bytes=0-20",(0,9)),
    ("bytes=3-3",(3,3)),(None,(0,9)),("bytes=-30",(0,9)),
])
def test_seek(header,expected):
    assert library_http.byte_range(header,10)==expected


@pytest.mark.parametrize("header",["bytes=11-","bytes=4-3","bytes=-0","bytes=-","bytes=1-2,3-5"])
def test_bad_range(header):
    with pytest.raises(ValueError):
        library_http.byte_range(header,10)


def test_loopback_and_picker(instance,tmp_path,monkeypatch):
    path=tmp_path/"private.mp4"
    path.write_bytes(bytes(range(100)))
    monkeypatch.setattr(library,"frames",lambda *_:iter([(0,Image.new("RGB",(8,8),"red"),1)]))
    instance.library.picker=lambda kind,stop:[path]
    with studio.server(0,instance) as httpd:
        t=threading.Thread(target=httpd.serve_forever,daemon=True)
        t.start()
        def call(method,url,body=None,**hdr):
            c=HTTPConnection("127.0.0.1",httpd.server_port,timeout=7)
            c.request(method,url,body=json.dumps(body) if body else None,headers=hdr)
            r=c.getresponse()
            data=r.read()
            c.close()
            return r,data
        auth={"X-Lab":instance.token,"Origin":f"http://127.0.0.1:{httpd.server_port}"}
        def post(**kw):
            r,data=call("POST","/library",kw,**auth)
            assert r.status==200
            return json.loads(data)
        try:
            assert call("GET","/library")[0].status==200
            assert call("POST","/library",dict(action="video"))[0].status==403
            assert call("POST","/library",dict(action="album",path=str(tmp_path)),**auth)[0].status==400
            assert call("GET","/local-media/foo/view/1")[0].status==403
            post(action="video")
            for _ in range(100):
                if not post(action="state")["job"]["active"]:
                    break
                time.sleep(.02)
            row=post(action="search",q="测试")["items"][0]
            assert str(tmp_path) not in str(row)
            assert call("GET",row["thumb"])[1][:2]==b"\xff\xd8"
            assert call("GET",row["thumb"].replace("thumb","view"))[0].status==403
            r,body=call("GET",row["view"],Range="bytes=20-30")
            assert r.status==206 and r.getheader("Content-Range")=="bytes 20-30/100"
            assert body==bytes(range(20,31))
            assert call("GET",row["view"],Range="bytes=120-")[0].status==416
            post(action="remove",key=row["src"])
            assert call("GET",row["view"])[0].status==404
            assert path.is_file()
        finally:
            httpd.shutdown()
            t.join(3)
