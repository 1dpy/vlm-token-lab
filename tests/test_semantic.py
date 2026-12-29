"""No checkpoint, labels or videos needed."""
import numpy as np
import pytest

from vlm_lab.semantic import split_option, direction, observe, compare, weights, pool, boundary
from vlm_lab.semantic_results import prediction, summarize
from vlm_lab.studio_io import validate, InvalidMedia


class Tokens:
    def texts(self,texts):
        self.last = texts
        code = {"one":[1.,0.],"two":[0.,1.]}
        return np.array([code.get(t,[0.,0.]) for t in texts])


def clip(k=3):
    return np.eye(2)[[0]*k+[1]*(8-k)]


@pytest.mark.parametrize("option,want",[
    ("From the beach to the field.",("the beach","the field")),
    ("从车站切换到花园。",("车站","花园")),
    ("Turn to the right",None),("From here",None)])
def test_pairs(option,want):
    assert split_option(option)==want


@pytest.mark.parametrize("q,want",[
    ("What happens after the door opens?",1),("What happened first?",-1),
    ("What happens before and after?",0),("Which breakfast?",0),
    ("最后呢",1),("之前发生了什么",-1)])
def test_direction(q,want):
    assert direction(q)==want


def test_directional_evidence_changes_on_reversal_with_identical_mean():
    model = Tokens()
    ev = observe(model,clip(),"Which order?",["From one to two","From two to one"])
    scores,detail = compare(ev,range(8),[0,2,5,7],[0,0])
    assert detail["cut"]==3
    assert np.argmax(scores["fused"])==0 and np.argmax(scores["reverse"])==1
    assert np.ptp(scores["mean8"])==0
    assert np.allclose(np.sum(detail["weights"],axis=1),1.)
    assert model.last==["which order?","one","two","two","one"]


def test_constant_frames_do_not_manufacture_temporal_order():
    raw = np.tile([.1,.2,.2,.1],(8,1))
    g = np.ones((8,8))
    v,w,k = pool(raw,g,np.arange(8),0,True)
    assert k==boundary(g)==4
    assert np.isclose(v[0],v[1])
    assert np.allclose(weights(g,np.zeros(8),0),.125)


def test_duplicate_run_shares_mass():
    v = clip(7)
    w = weights(v@v.T,np.arange(8),0)
    assert w[:7].sum()==pytest.approx(w[7],abs=.0002)
    assert np.isclose(w.sum(),1.)


def test_transient_evidence_survives_but_does_not_equal_peak():
    raw = np.array([[0.,.02]]*7+[[.07,.02]])
    v,_,_ = pool(raw,np.eye(8),np.arange(8),0,False)
    assert raw[:,0].mean()<.02<v[0]<.07 and np.isclose(v[1],.02)


def test_semantic_branch_has_no_position_prior():
    choices = ["one","two"]
    def result(options,b):
        ev = observe(Tokens(),clip(),"Question",options)
        return compare(ev,range(8),[0,3,4,7],b)[0]
    x,y = result(choices,[.7,.2]),result(choices[::-1],[.2,.7])
    for k in x:
        assert np.allclose(x[k],y[k][::-1])


@pytest.mark.parametrize("key,value",[
    ("pair",True),("query",[0.]*7),("direction",2),("gram",np.zeros((8,8))),
    ("matches",np.full((8,2),float("nan")))])
def test_invalid_evidence(key,value):
    ev = observe(Tokens(),clip(),"Q",["one","two"])
    ev[key] = value
    with pytest.raises(ValueError):
        compare(ev,range(8),[0,2,3,7],[.1,.2])


def test_choice_only_no_silent_fallback():
    for method in ("semantic","semantic_only"):
        with pytest.raises(InvalidMedia,match="选择题"):
            validate("video",method,"Tell me what happened.")
        assert validate("video",method,"Q\nA. one\nB. two")[1]=="AB"


def test_flip_tie_uses_display_order():
    r = {"scores":dict(flip=[2.,1.,2.,1.],four=[2.,1.,2.,1.])}
    assert prediction(r,"flip")==2 and prediction(r,"four")==0


def test_cluster_uncertainty_keeps_all_clips_from_one_source_together():
    keys = "four full single single8 best mean4 mean8 ends pooled4 vision reverse flat no_density fused_drop drop flip fused_flip fused"
    scores = {k:[1,0] for k in keys.split()}
    scores["fused"] = [0,1]
    rows = [dict(group="one-source",cut=None,scores=scores,answer=k) for k in (0,1,1,1)]
    out = summarize(rows)
    assert out["groups"]==1
    assert out["paired"]["fused-four"]==dict(fixed=3,lost=1,pp=50.,ci=[50.,50.])
