"""Retrieval policies, timed text and upgrades to existing local indexes."""
import json
import threading

import numpy as np
import pytest

from vlm_lab import library, library_captions as tracks
from vlm_lab.library_photos import expansion, shortlist, encode
from vlm_lab.library_text_search import matches, occurrence, search
from vlm_lab.studio import Studio


@pytest.mark.parametrize("mode,limit", [("strict",4), ("balanced",8), ("wide",16)])
def test_album_limit_is_shared_by_all_folders(mode,limit):
    results=[(.13,dict(kind="album",src=str(i%3))) for i in range(35)]
    results.insert(1,(.13,dict(kind="video")))
    rows=shortlist(results,mode)
    assert len(rows)==limit+1
    assert rows[1]["kind"]=="video"
    assert rows[-1]["similarity"]==.13


def test_floor_gap_and_empty():
    def test(scores,mode):
        return [r["similarity"] for r in shortlist([(s,dict(kind="album")) for s in scores],mode)]
    assert not test([.079,.064],"balanced")
    assert test([.125,.115,.099,.08],"balanced")==[.125,.115,.099]
    assert test([.08,.072],"wide")==[.08,.072]
    assert test([.11,.1],"strict")==[.11]


def test_expansion_retains_the_sentence():
    class Encoder:
        def texts(self, queries):
            assert len(queries)==2 and "bus" in queries[1]
            return np.eye(2)
    assert expansion("蓝色")==""
    assert expansion("红色公交车").endswith("red bus")
    raw,photo=encode(Encoder(),"远处停着一辆红色公交车")
    assert list(raw)==[1,0] and np.allclose(photo,[.8,.2])


@pytest.mark.parametrize("line",[
    "1\n00:01:06,500 --> 00:01:08,250\n<i>从这里</i>\n出发\n",
    "WEBVTT\n\n01:06.500 --> 01:08.250 align:start\n从这里 出发\n",
    "Dialogue: 0,0:01:06.50,0:01:08.25,Default,,0,0,0,,{\\i1}从这里\\N出发",
])
def test_parse_subtitle_formats(line):
    assert list(tracks.parse(line))==[[66.5,68.25,"从这里 出发",[]]]


def test_encoding_and_quoted_question():
    s="在河边说话"
    assert tracks.decode(s.encode("gb18030"))==s
    assert tracks.decode(s.encode("utf-16"))==s
    assert tracks.norm("Ｃhuán， 12。")=="chuán12"
    assert tracks.extract("帮我找一下视频中提到“青岛”那一段")=="青岛"
    assert tracks.extract("中国的春天")=="中国的春天"


def test_word_timing_and_no_short_fuzzy():
    rows=[[5.,8.,"时间到了",[5.1,5.3,6.2,6.4]]]
    assert list(matches(rows,"到了"))[0][1:3]==pytest.approx((6.2,6.85))
    assert not occurrence("照片","照相")
    assert occurrence("学习的小朋友","学习得小朋友")[0]<1.


def test_crossing_cue_boundaries():
    a=[1,2,"我们在",[]]
    assert list(matches([a,[2.1,4,"桥边见",[]]],"在桥边"))[0][1:3]==(1,4)
    assert not list(matches([a,[9,10,"桥边见",[]]],"在桥边"))


@pytest.fixture
def film(tmp_path):
    app=Studio()
    app.library.index=library.Index(tmp_path/"index")
    file=tmp_path/"demo.mp4"
    file.write_bytes(b"local")
    size,mtime=library.regular(file)
    with app.library.index.db() as db:
        db.execute("INSERT INTO sources VALUES (?,?,?,?,?)",("a"*32,str(file),"video",60,0))
        db.executemany("INSERT INTO samples(src,name,bytes,mtime,sec,vector,preview) VALUES (?,?,?,?,?,?,?)",
                       [("a"*32,"",size,mtime,t,np.zeros(2,dtype="<f2").tobytes(),b"")
                        for t in [0,20,21,22,40]])
    return app.library,file


def test_caption_refresh_does_not_touch_visual_index(film,monkeypatch):
    lib,file=film
    side=file.with_suffix(".srt")
    side.write_text("00:00:21,700 --> 00:00:24,000\n朝阳升起",encoding="utf8")
    def external(path, files,stop):
        return {p.name:list(tracks.parse(tracks.decode(p.read_bytes()))) for p,_ in files}
    monkeypatch.setattr(tracks,"subtitles",external)
    args=lib.index,"a"*32,lib.stop,lib.progress,"captions"
    assert tracks.update(*args)==1
    assert tracks.update(*args)==0
    hit=lib.action(dict(action="search",channel="captions",q="朝阳"))["items"][0]
    assert hit["point"]==21.7 and hit["id"]==4
    assert not lib.action(dict(action="search",channel="speech",q="朝阳"))["items"]
    assert lib.search("谁提到“朝阳”","all","",0)["channel"]=="words"
    assert lib.app.matcher is None
    side.write_text("00:00:40,000 --> 00:00:43,000\n咖啡和早餐",encoding="utf8")
    assert tracks.update(*args)==1
    assert not search(lib.index,"朝阳")
    assert search(lib.index,"咖啡")[0]["point"]==40.
    assert lib.index.sources()[0]["count"]==5
    lib.index.remove("a"*32)
    with lib.index.db() as db:
        assert db.execute("SELECT count(*) FROM tracks").fetchone()==(0,)
    assert file.exists() and side.exists()


def test_rollback_and_duplicate_speech(film):
    lib,file=film
    with lib.index.db() as db:
        db.executemany("INSERT INTO tracks VALUES (?,?,?,?,?)",
                       [("a"*32,k,"old",1,json.dumps({k:[[t,t+2,"去图书馆",[]]]}))
                        for k,t in (("speech",20.1),("captions",20.0))])
    assert len(search(lib.index,"图书馆"))==1
    assert search(lib.index,"图书馆")[0]["label"]=="captions"
    lib.stop.set()
    with pytest.raises(library.Cancelled):
        tracks.update(lib.index,"a"*32,lib.stop,lib.progress)
    assert len(search(lib.index,"图书馆"))==1
    file.write_bytes(b"new media")
    with pytest.raises(library.InvalidMedia):
        tracks.update(lib.index,"a"*32,threading.Event(),lib.progress)


def test_mixed_search_can_be_empty(film):
    lib,_=film
    text=np.array([1.,0.])
    assert not lib.index.rank(text,photo_vector=text,scope="all")
    assert lib.index.rank(text,photo_vector=text,scope="video")
    with pytest.raises(library.InvalidMedia):
        lib.action(dict(action="search",mode="bad"))
