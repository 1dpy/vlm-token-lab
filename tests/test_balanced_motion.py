"""R31 counterfactual and budgeting checks, independent of private videos."""
from itertools import permutations
import numpy as np
import pytest
from vlm_lab.balanced_motion import classify,parse,receivers,evidence
from vlm_lab.r31_data import MENUS,QUESTIONS,FAMILIES,triplet
from vlm_lab.r31_audit import target
from vlm_lab.r31_stats import draw,gate,outcomes,METHODS,summarize
from vlm_lab.studio_io import validate,InvalidMedia


def test_orders():
    for q in QUESTIONS:
        for kind,names in enumerate(FAMILIES):
            for name in names:
                for menu in MENUS:
                    for order in permutations(range(3)):
                        assert parse(q.format(name),[menu[i] for i in order])==(min(kind,1),list(order))


def test_media():
    q='Which direction is the person moving?\nA. Right\nB. Left\nC. Almost unchanged'
    assert validate('video','motion31',q)[1]=='ABC'
    for text in (q.replace('Left','Right'),q.replace('Right','Down'),q.replace('person','person or ball'),q.replace('A. ','').replace('B. ','').replace('C. ','')):
        with pytest.raises(InvalidMedia):
            validate('video','motion31_only',text)


def test_three_real_spans():
    obj=dict(frame_ids=[0,30,60,90],is_masked=[0]*4,
             bounding_boxes=[[x,.2,x+.12,.6] for x in (.25,.55,.25,.25)])
    left,right,stable=triplet(obj,100)
    assert [target(c) for c in (left,right,stable)]==[0,1,2]
    obj['is_masked'][1]=1
    assert triplet(obj,100) is None


def data():
    v=np.zeros((2,64,2),np.float32)
    v[0,16,0]=v[1,23,0]=1
    mask=np.zeros((2,64),bool)
    mask[:,::2]=True
    return v,mask,np.array([12.,0.],np.float32)


def test_conservation():
    a,m,w=data()
    dst=receivers(m)
    assert m[np.arange(2)[:,None],dst].all()
    _,mass=evidence(a,m,(200,320),w,'fused')
    assert np.allclose(mass.sum(1),1) and not mass[~m].any()
    with pytest.raises(ValueError):
        receivers(~np.ones_like(m))


def test_direction_and_permutation():
    a,m,w=data()
    p=dict(fused=np.stack([w,w]))
    q=QUESTIONS[1].format('book')
    for order in permutations(range(3)):
        for x,z in [(a,1),(a[::-1].copy(),0),(a[[0,0]],2)]:
            s,_,_=classify(x,m,(360,640),q,[MENUS[0][i] for i in order],[0]*3,p)
            assert order[s.argmax()]==z


def test_removed_evidence():
    a,m,w=data()
    a[0,16]=0
    a[0,17,0]=1
    x,_=evidence(a,m,(1,1),w,'kept')
    y,_=evidence(a,m,(1,1),w,'fused')
    assert x[0,0]==x[1,0] and y[1,0]-y[0,0]>.5


def test_pair_bootstrap():
    ix=draw([0,0,0,1,2,2])
    assert ix.shape==(10000,6) and (ix[:,3]==3).all()
    assert (ix[:,:3]<3).all() and (ix[:,4:]>3).all()
    assert np.array_equal(ix,draw([0,0,0,1,2,2]))


def test_triple_gate_and_shuffle():
    entries=[dict(group=0,labels=[2,0,1],order=[1,2,0])]*3
    clips=[]
    for y in [2,0,1]:
        clips.append([dict(scores={m:np.eye(3)[([1,2,0].index(y)-j)%3 if m=='fused' else 0]
                                   for m in METHODS}) for j in range(3)])
    rows=[dict(clips=clips,gray={k:[0,1,0] for k in METHODS})]*3
    assert gate(entries,rows)['advance']
    assert not gate(entries[:1],rows[:1])['advance']
    v=summarize(entries,rows)
    assert v['stats']['fused']['robust']==3 and v['stats']['full']['hits']==3
    assert v['permutation']['triple']==16.66667 and v['permutation']['acc']==33.33333
    assert v['delta']['retain']['triple']['ci']==[100.,100.]
    with pytest.raises(ValueError):
        outcomes([dict(entries[0],labels=[2,2,0])],rows[:1])
