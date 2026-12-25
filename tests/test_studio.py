"""Exercise the actual local routes and decoding without model weights or a GPU."""
import gzip
import http.client
from io import BytesIO
import json
from pathlib import Path
from threading import Thread
from urllib.parse import quote

from PIL import Image
import pytest
import torch

from vlm_lab import studio, studio_engine
from vlm_lab.probe_batch import pack_prompts
from vlm_lab.score_ties import audit
from vlm_lab.studio_io import InvalidMedia, decode, positions, validate


def picture():
    buf = BytesIO()
    Image.new("RGBA", (32, 21), "blue").save(buf, "PNG")
    return buf.getvalue()


def test_question_formats():
    q = "Which way?\r\n A.    Left \r\n B. Right  "
    assert validate("video","dual",q) == ("Which way?\nA. Left\nB. Right","AB")
    assert validate("video","joint","What is moving?") == ("What is moving?","")
    assert validate("image","contrast","  什么颜色？ ") == ("什么颜色？","")


@pytest.mark.parametrize("q",[
    "", " \n ", "a"*401, "<image>", "q\x00?", "Q\nA. Left", "Q\nB. Right\nC. Up",
    "Q\nA. Left\nC. Up", "Q\nA.Left\nB.Right", "Q\nA. a\nB. b\nC. c\nD. d\nE. e",
    "Q\nA. red\nA. blue", "A. a\nB. b", "Q\nA) Up\nB) Down",
])
def test_invalid_question(q):
    with pytest.raises(InvalidMedia):
        validate("video","dual",q)


def test_image_decode_and_type():
    im, times = decode("image",picture())
    assert times == [0.] and im[0].size == (32,21) and im[0].mode == "RGB"
    with pytest.raises(InvalidMedia):
        validate("video","contrast","Q?")
    for kind, data in (("image",b""),("video",picture()),("image",b"broken"),
                       ("image",b"x"*(8*1024**2+1)),("video",b"0000ftyp")):
        with pytest.raises(InvalidMedia):
            decode(kind,data)


@pytest.mark.parametrize("stamps",[
    list(range(7)), [0]*8, list(range(7))+[float("nan")], list(range(7))+[61]
])
def test_invalid_timing(stamps):
    with pytest.raises(InvalidMedia):
        positions(stamps)


def test_time_sampling_fallback():
    assert positions(range(61))[1][-1] == 60
    stamps = [12,12.01,12.02,12.03,12.04,12.05,12.06,18,20]
    ids, times = positions(stamps)
    assert ids == sorted(set(ids)) and len(ids) == 8
    assert times[0] == 0. and times[-1] == 8.
    assert times == [stamps[i]-12 for i in ids]


def test_decode_real_frames_in_memory():
    av = pytest.importorskip("av")
    data = BytesIO()
    with av.open(data,"w",format="mp4") as out:
        stream = out.add_stream("mpeg4",rate=10)
        stream.width,stream.height,stream.pix_fmt = 64,48,"yuv420p"
        for i in range(15):
            frame = av.VideoFrame.from_image(Image.new("RGB",(64,48),(i*15,30,30)))
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    frames,times = decode("video",data.getvalue())
    assert len(frames) == len(times) == 8
    assert times == pytest.approx([i/5 for i in range(8)])
    assert frames[0].getpixel((0,0))[0] < frames[-1].getpixel((0,0))[0]


def test_probe_batch_spans():
    q = (torch.tensor([8,3,4,1]),slice(1,3))
    neutral = (torch.tensor([8,7,1]),slice(1,2))
    for both,n in ((False,1),(True,2)):
        ids,spans = pack_prompts(q,neutral,both,0)
        assert ids.tolist() == [[8,3,4,1],[8,7,1,0]]*n
        assert spans == (q[1],neutral[1])*n


def test_features_are_single_asset_only(monkeypatch):
    engine = studio_engine.Engine()
    engine.active,engine.runner = "video",object()

    def fake(runner,frames,times,question,choices,mode,memo):
        if question=="fail":
            raise ValueError("failed prediction")
        hit = "features" in memo
        memo["features"] = 1
        return dict(cache_hit=hit,kept=[1,2])

    monkeypatch.setattr(studio_engine,"run_video",fake)
    def ask(digest,reuse=True,q="question"):
        return engine.predict("video",[],[],q,"","dual",digest,reuse)["cache_hit"]
    assert not ask("a") and ask("a",q="different question")
    assert not ask("b") and not ask("a")
    assert not ask("a",False) and not ask("a")
    with pytest.raises(ValueError):
        ask("a",q="fail")
    assert not ask("a")
    engine.clear(unload=True)
    assert not engine.memo and engine.runner is engine.active is engine.last is None


class Echo:
    cleared = False

    def switch(self,kind):
        return False

    def predict(self,kind,frames,times,q,choices,mode,digest,reuse):
        return dict(kind=kind,times=times,choices=choices)

    def clear(self,unload=False):
        self.cleared = unload


def test_decode_cache(monkeypatch):
    calls=[]
    def decode_stub(kind,data):
        calls.append(data)
        return [Image.new("RGB",(8,8))]*8, list(range(8))
    monkeypatch.setattr(studio,"decode",decode_stub)
    app=studio.Studio(Echo())
    def ask(data,reuse=True):
        return app.predict(data,"video","dual","Q?",reuse)
    assert not ask(b"one")["decode_hit"]
    warm=ask(b"one")
    assert warm["decode_hit"] and warm["decode_ms"] == 0 and len(warm["photos"]) == 8
    assert not ask(b"two")["decode_hit"] and not ask(b"two",False)["decode_hit"]
    assert not ask(b"two")["decode_hit"]
    assert calls==[b"one",b"two",b"two",b"two"]
    app.clear()
    assert app.decoded is None and app.engine.cleared


def test_running_local_studio():
    app = studio.Studio(Echo())
    with studio.server(0,app) as srv:
        thread = Thread(target=srv.serve_forever,kwargs=dict(poll_interval=.02),daemon=True)
        thread.start()
        try:
            host,port = srv.server_address
            assert host == "127.0.0.1"
            headers = {"X-Lab":app.token,"Origin":f"http://{host}:{port}"}
            def request(method,route,media=None):
                conn = http.client.HTTPConnection(host,port,timeout=5)
                try:
                    conn.request(method,route,media,headers)
                    res = conn.getresponse()
                    return res.status,res.read().decode("utf8")
                finally:
                    conn.close()
            status,home = request("GET","/")
            assert status == 200 and app.token in home and "/*SAMPLES*/null" not in home
            assert json.loads(request("GET","/progress")[1])["stage"] == "idle"
            headers.update({"X-Kind":"image","X-Question":quote("什么颜色？"),
                            "X-Mode":"contrast","X-Reuse":"1"})
            status,raw = request("POST","/predict",picture())
            record = json.loads(raw)
            assert status == 200 and record["question"] == "什么颜色？"
            assert record["photos"][0].startswith("data:image/jpeg;base64,")
            assert request("POST","/predict",b"")[0] == 413
            assert request("POST","/predict",b"broken")[0] == 400
            assert request("POST","/clear")[0] == 200 and app.engine.cleared
        finally:
            srv.shutdown()
            thread.join(timeout=1)


def test_audit_matches_archived_logits():
    with gzip.open("examples/video-test/records.json.gz","rt",encoding="utf8") as f:
        pairs=json.load(f)
    report = audit(pairs)
    assert report == json.loads(Path("examples/score-ties.json").read_text(encoding="utf8"))
    assert report["both_unique_vs_full"]["dual"] == {"n":141,"full":51,"method":55}
    pairs[0]["rows"][0]["modes"]["dual"]["logits"][0]=float("nan")
    with pytest.raises(ValueError):
        audit(pairs)


def test_optimization_archives():
    from vlm_lab.probe_speed import summary as probe
    from vlm_lab.repeat_questions import summary as repeat
    for name,fn in (("probe-speed",probe),("repeat-questions",repeat)):
        folder=Path("examples")/name
        rows=json.loads((folder/"records.json").read_text(encoding="utf8"))
        assert len({r["member"] for r in rows})==len(rows)==24
        assert fn(rows) == json.loads((folder/"summary.json").read_text(encoding="utf8"))
        if name=="repeat-questions":
            assert all(row["identical"] for row in rows)


def test_studio_http_archive():
    from vlm_lab.studio_benchmark import summarize
    folder=Path("examples/studio-http")
    rows=json.loads((folder/"records.json").read_text(encoding="utf8"))
    ref=json.loads(Path("examples/repeat-questions/records.json").read_text(encoding="utf8"))
    assert [x["member"] for x in rows]==[x["member"] for x in ref]
    for row in rows:
        for field in ("cold_ms","cold_decode_ms","warm_ms","warm_decode_ms","identical","frames_reused"):
            assert len(row[field])==3
        assert all(row["identical"]) and all(row["frames_reused"])
        assert all(elapsed>decode_ms>0 for elapsed,decode_ms in zip(row["cold_ms"],row["cold_decode_ms"]))
        assert row["warm_decode_ms"]==[0,0,0]
    assert summarize(rows)==json.loads((folder/"summary.json").read_text(encoding="utf8"))


def test_matched_regions_reproduce_audit():
    from vlm_lab.region_case import design
    pairs=json.loads(Path("examples/image-transfer/records.json").read_text(encoding="utf8"))
    case=json.loads(Path("examples/region-case.json").read_text(encoding="utf8"))
    row=next(r for p in pairs for r in p["rows"] if r["qid"]==case["qid"])
    ref=row["modes"]["single"]
    base=set(ref["kept"])
    assert ref["ids"]==case["baseline"]["ids"] and len(base)==200
    controls,victims=design(ref["kept"],row["score"],case["target"],500,374)
    assert controls==case["controls"] and len(controls)==7
    assert set(victims)==set(case["trials"])
    for name,drop in victims.items():
        trial=case["trials"][name]
        assert trial["removed"]==drop and len(trial["controls"])==len(controls)
        assert trial["target"]["ids"]==case["full"]["ids"]
        assert all(x["prediction"]==case["baseline"]["prediction"] for x in trial["controls"])
        for rectangle in controls:
            assert set(rectangle).isdisjoint(set(case["target"])|base)
            assert len((base-set(drop))|set(rectangle))==200
        assert len((base-set(drop))|set(case["target"]))==200
    with pytest.raises(ValueError):
        design(ref["kept"],row["score"],[0],500,374)
