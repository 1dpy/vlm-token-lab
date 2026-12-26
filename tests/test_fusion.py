import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from vlm_lab.fusion import expanded, mass, mask, offsets
from vlm_lab.fusion_metrics import distribution, measure
from vlm_lab.fusion_results import audit, compare, load, read, summarize, valid_cells
from vlm_lab.detail_head import visible_area


def test_causal_mask_applies_only_after_image_in_prefill_and_decode():
    b=torch.tensor([.5,.25])
    full=mask(b,1,6)[0,0]
    assert torch.equal(torch.isneginf(full),torch.ones(6,6,dtype=torch.bool).triu(1))
    assert torch.equal(full[3:,1:3],b.expand(3,-1))
    assert full[:3].tril().count_nonzero()==0
    assert torch.equal(mask(b,1,1,5)[0,0],full[5:])
    assert torch.equal(mask(b,1,2,4)[0,0],full[4:])
    with pytest.raises(ValueError):
        mask(b,1,2)


def test_identical_keys_recover_total_attention_in_ideal_case():
    # Two identical visual keys collapse to one. The last key represents text.
    x=torch.tensor([.2,.2,.75,-.2],dtype=torch.float64).softmax(0)
    m=mass([0,2],[(1,0,1.)])
    base=np.array([.2,.75])
    compact=distribution(np.r_[base+offsets("local",m),-.2])
    assert np.allclose(compact,[x[0]+x[1],x[2],x[3]])
    assert np.exp(offsets("uniform",m)).sum()==pytest.approx(m.sum())
    assert np.all(offsets("zero",m)==0)
    with pytest.raises(ValueError):
        mass([0,2],[(1,0,.4),(1,2,.5)])


def test_pool_masks_padding_respects_question_gap_and_ties():
    v=torch.ones(576,2)
    area=np.zeros(576)
    area[[0,1,2,3,4,5,24,25,26]]=1
    r=np.zeros(576)
    r[24]=1.51
    r[25]=1.5
    v[26]*=-1
    links,c=expanded(v,[0,2],area,r)
    assert [(a,b) for a,b,_ in links]==[(1,0),(3,2),(4,2),(25,0)]
    assert np.allclose([s for _,_,s in links],[1,1,.5,np.exp(-1)])
    assert np.allclose(c,1)


def test_js_zeros_large_values_and_symmetry():
    a,b=[10000.,0.],[0.,10000.]
    assert measure(a,b)["js"]==pytest.approx(np.log(2))
    assert measure(a,b)["tv"]==1
    assert measure(a,a)["js"]==0
    assert measure(a,b)["js"]==measure(b,a)["js"]
    assert measure([0.,0.],[2.,2.])["js"]==0
    assert not measure([0.,0.],[2.,2.])["exact"]
    with pytest.raises(ValueError):
        measure(a,[1,np.nan])


def test_bootstrap_keeps_two_questions_together():
    rows=[dict(modes=dict(a=dict(correct=x,js=float(x),ids=[1],prediction="a"),
                          b=dict(correct=not x,js=float(not x),ids=[2],prediction="b")))
          for x in [True,False,False,True]]
    c=compare(rows,"a","b",np.array([[0,0],[0,1],[1,1]]))
    assert c["gain"]==c["loss"]==2
    assert c["js"]["low"]==c["js"]["high"]==c["pp"]["high"]==0


@pytest.mark.parametrize("size",[(500,374),(501,372),(117,403),(3,170),(400,400)])
def test_visible_grid(size):
    assert valid_cells(size)==set(np.flatnonzero(visible_area(size)>0))


@pytest.mark.parametrize("phase",["dev","hold"])
def test_archive_and_tampering(phase):
    folder=Path("examples/fusion")/phase/"design.json"
    if phase=="hold" and not folder.exists():
        pytest.skip("Holdout follows the development freeze")
    pairs=load(folder.parent)
    design=read(folder)
    audit(design,pairs)
    assert summarize(pairs)==read(folder.parent/"summary.json")
    bad=copy.deepcopy(pairs)
    bad[0]["rows"][0]["modes"]["local"]["js"]+=.01
    with pytest.raises(ValueError,match="Distribution"):
        audit(design,bad)
    r=pairs[0]["rows"][0]
    r["expanded"]+=r["expanded"][:1]
    with pytest.raises(ValueError,match="Repeated"):
        audit(design,pairs)
