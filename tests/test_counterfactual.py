"""R30 design invariants, no local datasets, models or GPU."""
import numpy as np
import pytest
from PIL import Image
from vlm_lab.r30_data import bounds,change,wording,stem_id
from vlm_lab.r30_audit import confirm_geometry
from vlm_lab.r30_results import changes,decode,sample_ids,decision,evaluate,comparison,ci
from vlm_lab.studio import contrast_frames
from vlm_lab.studio_io import InvalidMedia


@pytest.mark.parametrize("task,axis",[("move",0),("side",2)])
def test_live_transform_matches_study(task,axis):
    x=np.arange(8*2*4*3,dtype=np.uint8).reshape(8,2,4,3)
    y=change(x,task)
    assert np.array_equal(y,np.flip(x,axis=axis))
    assert np.array_equal(change(y,task),x)
    assert np.array_equal(np.array([np.asarray(t) for t in contrast_frames([Image.fromarray(v) for v in x],task)]),y)


def test_invalid_transform():
    with pytest.raises(InvalidMedia):
        contrast_frames([None]*8,"arbitrary")
    with pytest.raises(InvalidMedia):
        contrast_frames([None]*7,"side")
    with pytest.raises(ValueError):
        change(np.ones((2,2)),"natural")


def test_frame_tolerance():
    assert bounds([1,87],88)==[1,87]
    assert bounds([1,88],88)==[1,87]
    with pytest.raises(ValueError):
        bounds([0,89],88)


@pytest.mark.parametrize("task",["move","side"])
def test_no_dev_template_in_confirmation(task):
    original,choices=wording(task,"dev",0,"bottle")
    questions=[wording(task,"confirm",k,"bottle")[0] for k in range(3)]
    assert len({stem_id(v) for v in [original]+questions})==4
    assert stem_id(original)==stem_id("   "+original.upper())
    assert len(set(choices))==3


def test_geometry_reversed_answer():
    r=dict(group="move",boxes=[[.15,.4,.25,.6],[.6,.5,.8,.7]],names=["x"],labels=[1,2],
           options=["No horizontal shift","To the right","To the left"])
    assert confirm_geometry(r)==[.2,.7]
    r["labels"].reverse()
    with pytest.raises(ValueError):
        confirm_geometry(r)


def test_wrong_flip_not_counted():
    labels=np.array([[0,1]]*5)
    predictions=np.array([[0,1],[1,0],[0,0],[1,1],[2,2]])
    cells=changes(predictions,labels)
    assert cells["flip"].sum()==2 and cells["both"].sum()==1
    assert cells["swapped"].sum()==cells["stuck_wrong"].sum()==1
    assert cells["neither"].sum()==2


def test_uniform_prediction_and_undefined_denominator():
    pred=np.full((4,2,3),2)
    y=np.array([[0,1]]*4)
    ix=sample_ids(np.array([0,0,1,1]))
    m,_=evaluate(pred,y,ix)
    assert m["both"]==m["flip"]==0 and m["conditional_pct"] is None and m["conditional_ci"] is None


def test_bootstrap_preserves_strata_and_pairing():
    idx=sample_ids(np.array([0,1,1,0]))
    assert np.all(np.isin(idx[:,:2],[0,3])) and np.all(np.isin(idx[:,2:],[1,2]))
    assert ci(np.array([1.,0.,0.,1.]),idx)==[50.,50.]
    y=np.array([[0,1]]*4)
    a=changes(y,y)
    b=changes(y[:,::-1],y)
    t=comparison(a,b,idx)
    assert t["both"]["ci"]==[100.,100.] and t["gain"]==4 and t["loss"]==0


def test_choice_rotation_maps_content_not_letter():
    z=np.eye(3)[np.array([[[0,2,1],[1,0,2]]])]
    assert decode(z).tolist()==[[[0,0,0],[1,1,1]]]
    with pytest.raises(ValueError):
        decode(z[:,:,:2])


def test_no_ad_hoc_gate():
    assert not decision(1,1,5)
    assert not decision(3,2,-1)
    assert not decision(4,1,2)
    assert decision(3,2,0)
