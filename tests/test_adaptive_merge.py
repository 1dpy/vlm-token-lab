from copy import deepcopy
import numpy as np
import pytest
import torch

from vlm_lab.adaptive_merge import describe,apply,gate,FEATURES,uncertainty,budget,select
from vlm_lab.r27_results import paired,evaluate,speed,VIDEO,BASE


def toy():
    # First omitted token maps to cell 0. Last is distant from every kept cell.
    v=torch.tensor([[1.,0.],[2.,1.],[-1.,0.],[0.,1.],[4.,1.]])
    return describe(v,v,[0,2],np.ones(5)/5,(1,1,5))


def test_receiver_and_inactive_rows():
    m=toy()
    assert m.support.tolist()==[True,False]
    assert torch.equal(m.residual,torch.tensor([[1.,1.],[0.,0.]]))
    assert torch.equal(apply(m),torch.tensor([[1.25,.25],[-1.,0.]]))


def test_zero_coefficients_are_fixed_baseline_and_gradients_flow():
    c=torch.zeros(len(FEATURES),requires_grad=True)
    m=toy()
    learned=apply(m,c)
    torch.testing.assert_close(learned,apply(m))
    learned.sum().backward()
    assert torch.isfinite(c.grad).all() and c.grad.abs().sum()>0


def test_full_selection_no_residual():
    v=torch.randn(8,5)
    m=describe(v,v,list(range(8)),torch.ones(8)/8,(2,2,2))
    assert not m.support.any()
    assert torch.equal(apply(m,torch.ones(8)),v)


def test_one_source_one_receiver():
    v=torch.tensor([[1.,0.],[2.,1.],[1.,0.]])
    m=describe(v,v,[0,2],np.ones(3)/3,(1,1,3))
    assert m.support.tolist()==[True,False]


def test_weights_bounded_for_extreme_inputs():
    x=torch.tensor([[1e6]*8,[-1e6]*8])
    assert gate(x,torch.ones(8)).tolist()==[.75,0.]


def test_bad_grid_rejected():
    with pytest.raises(ValueError):
        describe(torch.ones(2,3),torch.ones(2,3),[0],[.5,.5],(2,2,2))


@pytest.mark.parametrize("v",[[0.,0.],[-1.,2.],[float("nan"),0.],[1.]])
def test_entropy_bad(v):
    with pytest.raises(ValueError):
        uncertainty(v)


def test_entropy_only_controls_budget():
    assert budget([0,1],.75)==144
    assert budget([1,1],.75)==208
    assert uncertainty([1,1])==pytest.approx(1.)
    with pytest.raises(ValueError):
        budget([1.,1.],1.1)


@pytest.mark.parametrize("k",[144,176,208])
def test_shared_selection(k):
    v=torch.randn((512,6),generator=torch.Generator().manual_seed(27))
    a=np.linspace(.5,1.5,512)/512
    p=select(v,a,k)
    assert len(set(p.kept))==k and p.kept==sorted(p.kept)
    assert {x//64 for x in p.kept}==set(range(8))
    m=describe(v,v,p.kept,a,(8,8,8))
    assert torch.equal(m.base,v[p.kept])
    assert apply(m,torch.ones(8)).shape==(k,6)


def test_transfer_different_key_width():
    v=torch.randn(12,7)
    keys=torch.randn(12,4)
    m=describe(v,keys,[0,4,6,11],torch.ones(12)/12,(1,3,4))
    assert m.features.shape==(4,8) and apply(m).shape==(4,7)


def test_dependent_answers_stay_together():
    assert paired([[1],[1],[-1]],[3])==[[33.3333,33.3333]]


def test_dynamic_expected_budget_and_flip_counts():
    def answer(k):
        scores={m:[0.,1.,0.] for m in VIDEO}
        scores["learned"+str(k)]=[1.,0.,0.]
        scores["learned"]=[1.,0.,0.]
        return dict(scores=scores,label=0,budget=k,gate=[2,.25,.05])
    d=evaluate([dict(answers=[answer(k)]) for k in [144,208]])
    assert d["routing"]["mean_k"]==176 and d["routing"]["random_expected_hits"]==1
    assert d["paired"]["dynamic-expected"]["pp"]==50
    assert d["paired"]["learned-drop"]["gain"]==2
    assert d["paired"]["learned-drop"]["loss"]==0
    assert d["coverage"]["recoverable"]==2
    assert d["coverage"]["without_learned"]==0


def test_posthoc_coverage_counts_each_question_once():
    rows=[]
    for good in [("full","learned","legacy"),("full",),("constant","drop"),()]:
        scores={m:([1.,0.,0.] if m in good else [0.,1.,0.]) for m in VIDEO}
        rows.append(dict(scores=scores,label=0,budget=144,gate=[0,0.,0.]))
    c=evaluate([dict(answers=rows)])["coverage"]
    assert c==dict(any_fixed=2,without_learned=2,recoverable=1,
                   full_only_vs_drop=2,missed_by_all=1,min_gain_items=1)


def test_macros_average_sources():
    def ans(ok):
        return dict(k=170,gate=[0,0.,0.],output={k:"0" for k in BASE},correct={k:ok for k in BASE})
    s=evaluate([dict(answers=[ans(1)]),dict(answers=[ans(0),ans(0)])],True)
    assert s["scores"]["drop"]["macro_pct"]==50 and s["scores"]["drop"]["correct"]==1


def test_ordered_timing():
    rows=[dict(sha=i,trials=[dict(full=200,drop=100,legacy=110,learned=121,dynamic=100)]*3) for i in range(15)]
    assert speed(rows,rows)["paired_change_pct"]["learned-legacy"]==10.
    other=deepcopy(rows)
    other[-1]["trials"][0]["dynamic"]=float("nan")
    with pytest.raises(ValueError):
        speed(other,rows)
    with pytest.raises(ValueError):
        speed(rows[::-1],rows)
