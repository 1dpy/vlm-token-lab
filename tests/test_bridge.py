"""Numerical and integration checks that run without data, weights or CUDA."""
import numpy as np
from PIL import Image
import pytest
import torch

from vlm_lab.bridge import preview, layout, restore, encode
from vlm_lab.bridge_results import delta, distribution, js, timing, TASKS, TIMED
from vlm_lab.studio_io import validate
from vlm_lab import studio_engine


def sample():
    rng = np.random.default_rng(732)
    return [Image.fromarray(rng.integers(0,256,(32,32,3),dtype=np.uint8)) for _ in range(8)]


def test_preview_spatial_index():
    images = sample()
    x = preview(images)
    assert x.shape==(8,64,48)
    patch = np.asarray(images[2])[4:8,12:16].astype(np.float32).reshape(-1)/255.
    assert np.array_equal(x[2,11],patch)
    with pytest.raises(ValueError):
        preview(images[:-1])


def test_flash_is_selected_and_anchors_are_exact():
    x = np.zeros((8,64,48),np.float32)
    x[3,0,:] = 1.
    spec = layout(x,range(8))
    assert 3 in spec.anchors and spec.anchors[0]==0 and spec.anchors[-1]==7
    assert max(np.diff(spec.anchors))<=4
    source = torch.randn(256,12,dtype=torch.float16)
    output = restore(source,spec).reshape(8,64,12)
    assert torch.equal(output[list(spec.anchors)].reshape_as(source),source)


def test_motion_can_change_weights_within_a_frame():
    x = np.zeros((8,64,48),np.float32)
    x[2] = 1.
    x[1,:32] = 1.
    spec = layout(x,range(8),uniform=True)
    assert spec.weight[1,:32].min()>.99 and spec.weight[1,32:].max()<.01
    assert np.all((0<=spec.weight)&(spec.weight<=1))
    # Cell measurements, not the class or label, control the local mixture.
    v = torch.tensor([0.,1.,4.,9.]).repeat_interleave(64)[:,None]
    got = restore(v,spec).reshape(8,64)
    assert float(got[1,0])>.99 and float(got[1,-1])<.01


def test_irregular_times_and_repeated_timestamps():
    x = np.full((8,64,48),.5,np.float32)
    s = layout(x,[0,.1,1,2,3,4,5,6],uniform=True)
    assert np.allclose(s.weight[1],.1)
    s = layout(x,[0,0,1,2,3,4,5,6],uniform=True)
    assert np.isfinite(s.weight).all() and np.allclose(s.weight[1],.5)
    with pytest.raises(ValueError):
        layout(x,[0,1,2,2,1,3,4,5])
    with pytest.raises(ValueError):
        restore(torch.ones((255,1)),s)


def test_fit_respects_numpy_reference_and_time_reversal():
    x = preview(sample())
    t = np.array([0,.02,.09,.24,.39,.60,.99,1.])
    spec = layout(x,t)
    other = layout(x[::-1],1.-t[::-1])
    assert spec.anchors == tuple(7-i for i in reversed(other.anchors))
    for i in set(range(8))-set(spec.anchors):
        a = spec.anchors[spec.left[i]]
        b = spec.anchors[spec.right[i]]
        d = x[b].astype(float)-x[a]
        u = (t[i]-t[a])/(t[b]-t[a])
        expected = (((x[i]-x[a])*d).mean(1)+.0025*u)/((d*d).mean(1)+.0025)
        assert np.allclose(spec.weight[i],expected.clip(0,1),atol=.0001)
        assert np.allclose(spec.weight[i],1.-other.weight[7-i],atol=.0001)


class FakeVideo:
    def __init__(self):
        self.calls = []
        self.budgets = []

    def encode(self,frames):
        self.calls.append(len(frames))
        return torch.ones((64*len(frames),6)),None

    def prompt(self,question,times):
        return None,None

    def score(self,ids,region,v):
        return np.arange(len(v),dtype=float)

    def inputs(self,ids,v,kept):
        self.budgets.append(len(v))
        assert len(v)==len(kept)
        return {}

    def predict(self,args,choices):
        return "A",[1.,0.]


def test_verifier_reuses_only_pixels_and_recomputes_option_text(monkeypatch):
    import time
    from vlm_lab import semantic_encoder
    class FakeEncoder:
        def __init__(self):
            self.encoded = 0

        def images(self,frames):
            self.encoded += len(frames)
            return np.tile([1.,0.],(8,1))

        def texts(self,words):
            return np.array([[1.,0.] if w=="correct" else [0.,1.] for w in words])

    monkeypatch.setattr(semantic_encoder,"Encoder",FakeEncoder)
    monkeypatch.setattr(torch.cuda,"reset_peak_memory_stats",lambda:None)
    monkeypatch.setattr(torch.cuda,"max_memory_allocated",lambda:0)
    monkeypatch.setattr(studio_engine,"tick",time.perf_counter)
    engine = studio_engine.Engine()
    runner = FakeVideo()
    engine.active,engine.runner = "video",runner
    def ask(first,second,k="asset"):
        q = f"Q\nA. {first}\nB. {second}"
        return engine.predict("video",sample(),list(range(8)),q,"AB","semantic_only",k)
    initial = ask("incorrect","correct")
    assert initial["semantic"]["base"]=="A" and initial["compressed"]=="B"
    assert not initial["semantic"]["cache_hit"] and initial["count"]==176
    second = ask("correct","incorrect")
    assert second["semantic"]["cache_hit"] and second["compressed"]=="A"
    assert not ask("correct","incorrect","other")["semantic"]["cache_hit"]
    assert runner.semantic_encoder.encoded==16 and runner.calls==[4,4]


def test_fast_only_skips_full_pass_and_preserves_cache_boundaries(monkeypatch):
    import time
    monkeypatch.setattr(torch.cuda,"reset_peak_memory_stats",lambda:None)
    monkeypatch.setattr(torch.cuda,"max_memory_allocated",lambda:0)
    monkeypatch.setattr(studio_engine,"tick",time.perf_counter)
    frames = sample()
    runner = FakeVideo()
    engine = studio_engine.Engine()
    engine.active, engine.runner = "video", runner
    def ask(mode,asset):
        q,c = validate("video",mode,"Where?\nA. Left\nB. Right")
        return engine.predict("video",frames,list(range(8)),q,c,mode,asset)
    a = ask("bridge_only","a")
    assert runner.calls==[4] and runner.budgets==[176]
    assert a["compressed_only"] and a["original"] is None and a["full_ms"] is None
    assert not a["cache_hit"] and "features" not in engine.memo
    b = ask("bridge","a")
    assert b["cache_hit"] and not b["full_cache_hit"] and runner.calls==[4,8]
    assert b["compressed"]==a["compressed"] and a["kept"]==b["kept"]
    assert ask("quick","a")["cache_hit"]
    assert not ask("bridge_only","other")["cache_hit"]
    assert runner.calls==[4,8,4] and runner.budgets==[176,512,176,512,176,176]


def test_early_fusion_does_not_consume_full_features():
    runner = FakeVideo()
    y,spec = encode(runner,sample(),range(8))
    assert runner.calls==[4] and y.shape==(512,6)
    assert len(spec.metadata()["right_weights"])==8


def test_direct_only_submits_real_timestamps_and_maps_display_positions(monkeypatch):
    import time
    monkeypatch.setattr(torch.cuda,"reset_peak_memory_stats",lambda:None)
    monkeypatch.setattr(torch.cuda,"max_memory_allocated",lambda:0)
    monkeypatch.setattr(studio_engine,"tick",time.perf_counter)
    engine = studio_engine.Engine()
    runner = FakeVideo()
    calls = []
    runner.prompt = lambda q,t: (calls.append(t),None)
    engine.active,engine.runner = "video",runner
    def ask(m):
        return engine.predict("video",sample(),list(range(8)),"Q","AB",m,"asset")
    r = ask("four_only")
    assert r["full_ms"] is None and runner.calls==[4] and calls==[r["four"]["anchors"]]
    assert len(r["kept"])==176 and {i//64 for i in r["kept"]}==set(calls[0])
    assert all(a//64 in calls[0] and b in r["kept"] for a,b,w in r["links"])
    direct = ask("four")
    assert direct["cache_hit"] and not direct["full_cache_hit"]
    assert direct["kept"]==r["kept"] and runner.calls==[4,8]
    assert calls[1]==list(range(8)) and calls[2]==calls[0]
    assert not ask("bridge_only")["cache_hit"] and runner.calls==[4,8,4]


def test_project_local_views_to_original_timestamps():
    from vlm_lab.four_live import on_timeline
    from vlm_lab.evidence import Plan
    p=Plan([0,64,128,192],[(64,128,129)],[(63,64,.9)],np.ones(256),np.ones(256))
    out=on_timeline(p,[0,3,5,7])
    assert out.kept==[0,192,320,448] and out.swaps==[(192,320,321)]
    assert out.links==[(63,192,.9)] and out.score[64]==0 and out.response[448]==1
    with pytest.raises(ValueError):
        on_timeline(p,[0,3,3,7])


def test_numeric_summary_and_counterexamples():
    assert js(distribution([2.,3.]),distribution([1.,2.]))==0.
    d = delta(np.array([False,True,False]),np.array([True,False,True]))
    assert (d["gain"],d["loss"],d["pp"])==(2,1,33.3333)
    with pytest.raises(ValueError,match="Timing sources"):
        timing([],[])


def test_latency_uses_per_source_pairs():
    from hashlib import sha256
    rows = [dict(task=t,idx=i) for t in TASKS for i in range(8)]
    order = [(t,i) for t in TASKS for i in sorted(range(8),
             key=lambda j:sha256(f"bridge-23/{t}/{j}".encode()).digest())]
    data = []
    for j,(task,i) in enumerate(order):
        trial = []
        for n in range(4):
            k = (j+n)%4
            trial.append([[m,(1+j)*(60 if m=="bridge" else 100)] for m in TIMED[k:]+TIMED[:k]])
        data.append(dict(task=task,idx=i,rounds=trial,fallbacks=[]))
    assert timing(rows,data)["reduction_pct"]["quick"]["median"]==40.
    data[-1]["rounds"][-1].reverse()
    with pytest.raises(ValueError,match="Order changed"):
        timing(rows,data)
