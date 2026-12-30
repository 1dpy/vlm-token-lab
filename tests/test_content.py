"""Synthetic inputs only. Portable tests run without downloading any model."""
import numpy as np
import pytest
from vlm_lab.r32_results import METHODS,decision,paired,summary,speed


def test_confidence_resamples_sources():
    x=np.array([[1,0,0,0,0,1],[0,1,0,1,1,1]])
    d=paired(x,np.array([1,3]))
    assert d['kept']['pp']==25 and d['kept']['ci']==[0,100]


def test_repairs_and_losses():
    def q(stem,a,b):
        return dict(stem=stem,y=0,group=2,z={m:[int(v),int(not v)] for m,v in zip(METHODS,[a]*5+[b])})
    r=[dict(items=[q('a',1,0),q('b',0,1),q('c',0,1)])]
    x=summary(r,{'a'},2)
    assert x['fixed']['kept']==2 and x['broken']['kept']==1 and x['n']==3 and x['sources']==1
    assert summary(r,{'a'},'fresh')['n']==2


def test_adoption_requires_generalization():
    x={'delta':{m:dict(pp=3,ci=[1,6]) for m in METHODS[:-1]},'n':100}
    assert decision(x,x,dict(relative=5))
    assert not decision(x,x,dict(relative=11))
    assert not decision(x,dict(n=0),dict(relative=0))
    x['delta']['kept']['ci'][0]=0
    assert not decision(x,x,dict(relative=5))


def test_time_pairing():
    t=[dict(source=i,times={m:[2,3,8] for m in METHODS}) for i in range(24)]
    assert speed(t,t)['relative']==0
    with pytest.raises(ValueError):
        speed(t,t[::-1])


def test_selected_regions():
    pytest.importorskip('torch')
    pytest.importorskip('transformers')
    from vlm_lab.content_fusion import select,TILES
    for n in (64,512):
        idx=select(np.random.default_rng(7).random((7,n)))
        assert idx==sorted(set(idx)) and 64*len(idx)==22*n
        assert all(set(g)&set(idx) for g in TILES[:n//64].reshape(-1,4))


def test_content_is_a_residual():
    torch=pytest.importorskip('torch')
    pytest.importorskip('transformers')
    from vlm_lab.content_fusion import summarize
    v=torch.ones(64,3)
    mask=torch.tensor([1.]*22+[0.]*42)
    args=(torch.ones(2,4,64)/64,2,torch.eye(4)[2:],mask,torch.ones(2,3))
    first=summarize(v,*args,'fusion')
    assert torch.allclose(first['residual'],torch.zeros(2,3),atol=1e-6)
    v[22:]*=-1
    second=summarize(v,*args,'fusion')
    kept=summarize(v,*args,'kept')
    assert torch.allclose(first['content'],kept['content'])
    assert torch.allclose(second['residual'],-2*kept['content'])
    assert 'residual' not in kept and 'omitted' not in kept
