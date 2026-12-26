"""CPU tests for replay guardrails, the paired design and the archived GPU results."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vlm_lab import studio_engine
from vlm_lab.replay_kernels import Graph
from vlm_lab.replay_results import ROOT,audit,load,paired,summarize
from vlm_lab.replay_runner import ReplayRunner,bucket,pad_right


def test_buckets_never_shorten():
    for n in range(1,1025):
        for depth in (5,30):
            b=bucket(n,depth)
            if b is not None:
                assert n<=b and (640<=n<=768 or depth==30 and 321<=n<=448)
    assert [bucket(i,30) for i in (320,321,339,340,341,384,385,396,448,449,454,640,768,769)]==[
        None,340,340,340,384,384,448,448,448,None,None,768,768,None]
    assert bucket(445,5) is None and bucket(659,5)==768
    x=torch.randn(1,396,3)
    with pytest.raises(ValueError,match="truncate"):
        pad_right(x,384)
    y=pad_right(x,448)
    assert torch.equal(y[:,:396],x) and not y[:,396:].count_nonzero()


def test_fallback_is_full_length():
    fast=object.__new__(ReplayRunner)
    fast.vision_only=False
    fast.fallbacks=[]
    fast.original=Mock()
    args={"input_ids":torch.arange(454)[None]}
    fast.predict(args,"AB")
    fast.original.predict.assert_called_once_with(args,"AB")
    assert fast.fallbacks==[["answer",454]]


def test_graph_has_fresh_inputs_and_independent_outputs():
    g=object.__new__(Graph)
    g.inputs=[torch.zeros(2)]
    g.out=torch.zeros(2)
    g.graph=SimpleNamespace(replay=lambda:g.out.copy_(g.inputs[0]*2))
    first=g(torch.tensor([1.,2.]))
    second=g(torch.tensor([5.,6.]))
    assert first.tolist()==[2.,4.] and second.tolist()==[10.,12.]
    for x in (torch.ones(3),torch.ones(2,dtype=torch.long)):
        with pytest.raises(ValueError):
            g(x)


def test_retry_drops_partial_features(monkeypatch):
    engine=studio_engine.Engine()
    engine.active="video"
    engine.runner=object()
    fast=Mock(build_ms=0.,fallbacks=[])
    engine.fast=fast
    def run(runner,*args):
        memo=args[-1]
        if runner is fast:
            memo["features"]="stale"
            raise RuntimeError("failed capture")
        assert runner is engine.runner and not memo
        return dict(kept=[1])
    monkeypatch.setattr(studio_engine,"run_video",run)
    out=engine.predict("video",[],[],"q","AB","project","digest",replay=True)
    fast.close.assert_called_once()
    assert not out["replay"]["active"] and engine.fast is None
    monkeypatch.setattr(studio_engine,"verified_video",lambda:False)
    out=engine.predict("video",[],[],"q","AB","project","digest",replay=True)
    assert "配置检查" in out["replay"]["reason"]


def test_paired_estimator_pairs_before_taking_median():
    records=[dict(source=s,trial=j,method=m,ms=t) for s in ("a","b","c")
             for m,series in (("old",[1,2,3,30,50]),("new",[2,4,1,60,1])) for j,t in enumerate(series)]
    p=paired(records,"new","old")
    assert p["ratio"]==2 and p["ci"]==[2,2] and p["faster"]==0


@pytest.mark.parametrize("phase",["dev","fresh","revisit"])
def test_archive(phase):
    folder=ROOT/phase
    meta,rows,times=load(folder)
    audit(meta,rows,times)
    assert summarize(rows,times)==json.loads((folder/"summary.json").read_bytes())
    if times:
        times[1]["method"]=times[0]["method"]
        with pytest.raises(ValueError,match="rotation"):
            audit(meta,rows,times)
    else:
        rows[0]["rows"][0]["checks"]["map1"]=False
        with pytest.raises(ValueError,match="Mismatch"):
            audit(meta,rows,times)
