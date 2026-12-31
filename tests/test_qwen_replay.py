"""CPU-only safeguards for the R34 path and measurement protocol."""
from collections import Counter
import numpy as np
import pytest
from vlm_lab.r34_results import order,METHODS,decision,agree,pair_saving,timing


def test_no_missing_or_starved_method():
    for r in range(3):
        orders=[order(i,r) for i in range(48)]
        assert all(sorted(a)==sorted(METHODS) for a in orders)
        for column in zip(*orders):
            assert Counter(column)=={k:12 for k in METHODS}


def test_time_ratio_keeps_pair_together():
    a=pair_saving([90,110,95,105],[100]*4)
    assert np.allclose(a['ci'],0)
    assert abs(a['pct'])<1e-9 and a['wins']==2
    with pytest.raises(ValueError):
        pair_saving([1,2,3],[4,5,6])


def test_timing_median_and_shape():
    rows=[dict(ms={k:[2.0,400,1] for k in METHODS}) for _ in range(48)]
    result=timing(rows)
    assert result['ms']['short']==2 and result['calls']==576
    with pytest.raises(ValueError):
        timing(rows[:-1])


def test_implementation_drift_blocks_adoption():
    d=dict(pct=9,ci=[1,14])
    assert decision(d,True,True)
    assert not decision(d,False,True)
    assert not decision(d,True,False)
    assert not decision(dict(d,pct=4.99),True,True)
    assert not decision(dict(d,ci=[0.,12]),True,True)


def test_same_answer_requires_same_evidence():
    a=dict(z=[.2,.1],idx=[12,23],counts=[7,5])
    assert agree(a,dict(a))
    for b in [dict(a,z=[.1,.2]),dict(a,counts=[6,4]),dict(a,idx=[12,24])]:
        assert not agree(a,b)


def test_padding_does_not_shift_or_truncate():
    torch=pytest.importorskip('torch')
    pytest.importorskip('transformers')
    from vlm_lab.qwen_replay import pad
    x=torch.randn(3,1,5,8)
    p=pad(x,7,2)
    assert torch.equal(x,p[:,:,:5,:]) and not p[:,:,5:,:].count_nonzero()
    with pytest.raises(ValueError):
        pad(x,4,2)


def test_graph_mask_preserves_fusion():
    torch=pytest.importorskip('torch')
    pytest.importorskip('transformers')
    from vlm_lab.qwen_replay import merge
    from vlm_lab.selective_evidence import fuse,select
    gen=torch.Generator().manual_seed(3401)
    for i in range(3):
        h=torch.randn(256,24,generator=gen)
        v=torch.randn(256,12,generator=gen)+i
        r=torch.rand(256,generator=gen)
        kept=select(r)
        a=fuse(h,v,kept,r,True)
        b=merge(h,v,kept,r)
        assert all(torch.equal(x,y) for x,y in zip(a,b))
