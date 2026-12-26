import copy
import json

import numpy as np
import pytest
import torch

from vlm_lab.evidence import Plan,apply_plan
from vlm_lab.temporal import MODES,mix,residuals
from vlm_lab.temporal_data import ROOT,PHASES
from vlm_lab.temporal_results import audit,audit_row,interval,load,summarize
from vlm_lab.temporal_precision import summary as readout_summary


def test_last_layer_precision_check():
    meta,data,_=load(ROOT/"fresh")
    record=json.loads((ROOT/"fresh/readout.json").read_bytes())
    assert record["summary"]==readout_summary(meta,data,record["rows"])
    record["rows"][0]["dual"]["scores"][0]+=1
    with pytest.raises(ValueError):
        readout_summary(meta,data,record["rows"])


def test_orthogonality_and_equal_norm_control():
    torch.manual_seed(1)
    r,d=torch.randn(12,18),torch.randn(12,18)
    d[0]=0
    r[1]=0
    r[2]=d[2]
    projected,scaled,ratio=residuals(r,d,torch.arange(12)==2)
    assert (projected*d).sum(1).abs().max()<2e-6
    torch.testing.assert_close(scaled.norm(dim=1),projected.norm(dim=1))
    torch.testing.assert_close(projected[0],r[0])
    assert torch.equal(ratio[:3],torch.tensor([1.,0.,0.]))
    assert (ratio<=1.).all() and torch.isfinite(ratio).all()


def test_temporal_component_and_same_frame_denominator():
    v=torch.zeros(512,2)
    # Source 1 at time zero, target 64 at time one, reference 0.
    v[0]=torch.tensor([1.,0.])
    v[1]=torch.tensor([3.,4.])
    v[65]=torch.tensor([2.,2.])
    choice=Plan([64],[],[(1,64,.8),(65,64,.8)],None,None)
    for mode,x in [("project",[0,4]),("scale",[2.4,3.2]),("stop",[0,0])]:
        z,g=mix(v,choice,mode,True)
        torch.testing.assert_close(z[0],(torch.tensor(x)+v[65])/8)
        if mode!="stop":
            assert g==pytest.approx([.8])
    choice.links=[(0,64,.75)]
    for mode in ("project","scale","stop"):
        assert mix(v,choice,mode)[0].count_nonzero()==0


def test_spatial_links_are_unchanged_and_duplicate_sources_rejected():
    v=torch.randn(512,16)
    plan=Plan([1],[],[(0,1,.65)],None,None)
    for m in ("project","scale","stop"):
        assert torch.equal(mix(v,plan,m)[0],apply_plan(v,plan))
    plan.links.append((0,65,.67))
    with pytest.raises(ValueError):
        mix(v,plan,"project")


def test_time_reversal_preserves_aligned_update():
    v=torch.randn(512,32)
    def rev(k):
        return (7-k//64)*64+k%64
    for mode in ("project","scale","stop"):
        a=Plan([2,64],[],[(1,64,.75),(3,2,.7)],None,None)
        b=Plan(sorted(rev(i) for i in a.kept),[],[(rev(i),rev(j),w) for i,j,w in a.links],None,None)
        y=mix(v,a,mode)[0]
        z=mix(v.reshape(8,64,32).flip(0).reshape(512,32),b,mode)[0]
        torch.testing.assert_close(y,z.flip(0))


def test_cluster_bootstrap_weights_questions_not_means():
    value=interval([0,0,0,1],np.array([0,0,0,1]),np.array([[0,1],[1,0]]))
    assert value==dict(mean=.25,low=.25,high=.25)


@pytest.mark.parametrize("phase",PHASES)
def test_offline_archive(phase):
    a,b,t=load(ROOT/phase)
    assert tuple(a["modes"])==MODES
    audit(a,b,t)
    assert summarize(a,b,t)==json.loads((ROOT/phase/"summary.json").read_bytes())
    row=copy.deepcopy(b[0]["rows"][0])
    row["scales"].append(0.)
    with pytest.raises(ValueError):
        audit_row(row,a["inputs"][0]["items"][0])
    if phase=="fresh":
        t[0]["logits"][0]+=1
        with pytest.raises(ValueError,match="Timing"):
            audit(a,b,t)
