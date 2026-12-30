"""Synthetic checks of the R33 pairing, decision, grid and merge invariants."""
import numpy as np
import pytest
from vlm_lab.r33_results import report,adopt,check_item,ARMS


def test_blind_controls_cannot_solve_both():
    y=np.array([[0,1],[1,0]])
    r=report(y,dict(full=y,gray=np.zeros_like(y),smol=1-y))
    assert r['stats']['gray']['hits']==2 and r['stats']['gray']['both']==0
    assert r['stats']['smol']['opposite']==2
    assert r['delta']['full-gray']['pair']['ci']==[100.,100.]


def test_truth_must_change_with_image():
    with pytest.raises(ValueError):
        report(np.zeros((2,2)),{})


def test_effect_keeps_both_images_together():
    y=np.array([[0,1],[0,1]])
    a=report(y,{'drop':np.array([[0,1],[1,0]]),'selective':np.array([[1,0],[0,1]])})
    d=a['delta']['selective-drop']
    assert d['fixed']==d['broken']==2
    assert d['single']=={'pp':0.,'ci':[-100.,100.]}


def test_gate_does_not_accept_regression():
    y=np.tile([0,1],(10,1))
    arms={k:1-y for k in ARMS}
    arms['selective']=y
    r=report(y,arms)
    assert adopt(r,dict(relative=0))
    assert not adopt(r,dict(relative=11))
    r['stats']['drop']['positive']=10
    r['stats']['selective']['positive']=9
    assert not adopt(r,dict(relative=0))


def functions():
    pytest.importorskip('transformers')
    torch=pytest.importorskip('torch')
    from vlm_lab.selective_evidence import uniform,select,fuse
    return torch,uniform,select,fuse


def test_uniform_and_question_follow_raster_order():
    torch,uniform,select,_=functions()
    fixed=uniform('cpu').tolist()
    assert fixed==sorted(set(fixed)) and len(fixed)==32
    assert len({(i//64,(i%16)//2) for i in fixed})==32
    chosen=select(torch.ones(256)).tolist()
    sample={k:dict(idx=fixed if k=='uniform' else chosen,counts=[224,32] if k=='mean' else [0,0]) for k in ARMS}
    check_item(sample)
    sample['uniform']['idx']=fixed[::-1]
    with pytest.raises(ValueError):
        check_item(sample)


def test_incompatible_values_cannot_change_receivers():
    torch,_,select,fuse=functions()
    relevance=torch.ones(256)
    idx=select(relevance)
    v=torch.ones(256,5)
    v[idx]*=-1
    y,count=fuse(v,v,idx,relevance,True)
    assert torch.equal(y,v[idx]) and count.tolist()==[0,0]


def test_compatible_merge_preserves_norm():
    torch,_,select,fuse=functions()
    r=torch.ones(256)
    idx=select(r)
    v=torch.ones(256,4)
    x=torch.randn(256,8,generator=torch.Generator().manual_seed(3))
    y,count=fuse(x,v,idx,r,True)
    assert count[0]==224 and count[1]>0
    assert torch.allclose(y.norm(dim=-1),x[idx].norm(dim=-1),atol=1e-5)
    assert not torch.allclose(y,x[idx])
