from copy import deepcopy
import numpy as np
import pytest
import torch
from vlm_lab.retention import (K, TILES, UNIFORM, indices, motion, relevance, positions)
from vlm_lab.r28_choice import divergence, choose
from vlm_lab.r28_results import clustered, timing, evaluate, tiles, TIMED, METHODS


def test_spatial_partition_and_budget():
    assert sorted(TILES.ravel())==list(range(512))
    assert len(set(UNIFORM))==K==176
    for tile in TILES.reshape(-1,4):
        assert list(tile-tile[0])==[0,1,8,9]


@pytest.mark.parametrize("mode",["region","pair"])
def test_fixed_unique_coverage(mode):
    x=np.random.default_rng(3).random(512)
    a=positions(x,mode,np.zeros((4,64)))
    assert a==sorted(set(a)) and len(a)==K and tiles(a)==128
    assert a==positions(x.copy(),mode,np.zeros((4,64)))
    if mode=="pair":
        assert sum(i//64%2==0 and i+64 in a for i in a)>=64


def test_word_scale_and_word_order():
    x=np.random.default_rng(9).random((3,512))
    assert np.allclose(relevance(x),relevance((x*np.arange(1,4)[:,None])[::-1]))
    assert np.allclose(relevance(np.ones((2,512))),np.log(2))


@pytest.mark.parametrize("x",[np.zeros((1,512)),np.ones((4,511)),np.full((1,512),np.nan),
                              -np.ones((2,512)),np.ones((0,512))])
def test_bad_word_map(x):
    with pytest.raises(ValueError):
        relevance(x)


def test_isolated_question_signal_changes_spatial_anchor():
    x=np.ones((1,512))
    base=positions(relevance(x),"region")
    x[:,511]=80
    variant=positions(relevance(x),"region")
    assert 511 in variant and 511 not in base
    assert len(variant)==len(base)


def test_temporal_contrast():
    v=torch.ones(512,4)
    v[511]*=-1
    d=motion(v)
    assert d[-1,-1]==2 and np.isclose(d.sum(),2)
    s=positions(np.ones(512),"pair",d)
    assert 511 in s and 447 in s


def test_original_text_and_sequence_are_untouched():
    cols=torch.tensor([False,False]+[True]*256+[False]+[True]*256+[False,False])
    keep=indices(cols,UNIFORM)
    assert int(cols[keep].sum())==K
    assert keep[~cols[keep]].tolist()==[0,1,258,515,516]
    assert torch.all(keep.diff()>0)
    assert torch.equal(torch.where(cols)[0][UNIFORM],keep[cols[keep]])


@pytest.mark.parametrize("kept",[UNIFORM[:-1],[0]*176,UNIFORM[1:]+[512],[-1]+UNIFORM[1:]])
def test_reject_wrong_budget(kept):
    with pytest.raises(ValueError):
        indices(torch.ones(512,dtype=torch.bool),kept)


def test_distribution_choice_excludes_labels_and_is_shift_invariant():
    full=np.array([[.2,1.,2.],[1.,3.,.6]])
    assert np.allclose(divergence(full,full+25),0)
    assert choose(full,dict(region=full,pair=full))[0]=="region"
    assert choose(full,dict(region=full[:,::-1],pair=full))[0]=="pair"


def test_cluster_and_direction():
    assert clustered([[1],[-1],[1]],[3])==[[33.3333,33.3333]]
    def question(f,d,r):
        answers={k:[1.,0.,0.] for k in METHODS}
        for k,hit in [("full",f),("drop",d),("retain",r)]:
            if not hit:
                answers[k]=[0.,1.,0.]
        return dict(scores=answers,label=0,old=UNIFORM,new=UNIFORM)
    m=evaluate([dict(answers=[question(1,0,1),question(0,0,1),question(1,1,0)])])
    assert m["missed"]==1 and m["scores"]["retain"]["restored"]==1
    assert m["paired"]["retain-drop"]["gain"]==2 and m["paired"]["retain-drop"]["loss"]==1
    assert m["audit"]["gain_full_wrong"]==1 and m["audit"]["loss_full_right"]==1


def test_timing_rejects_unpaired_and_uses_per_clip_medians():
    rows=[dict(sha=i,trials=[dict(zip(TIMED,[100.,200.,180.,150.,k])) for k in (199,190,900)])
          for i in range(20)]
    result=timing(rows,rows)
    assert result["paired_change_pct"]["drop"]==-.5 and result["faster"]["drop"]==20
    with pytest.raises(ValueError):
        timing(rows[::-1],rows)
    bad=deepcopy(rows)
    bad[3]["trials"][1]["full"]=float("nan")
    with pytest.raises(ValueError):
        timing(bad,rows)


@pytest.mark.parametrize("mode",["retain","retain_only","reuse5","drop176"])
def test_video_comparison_requires_distinct_options(mode):
    from vlm_lab.studio_io import validate, InvalidMedia
    with pytest.raises(InvalidMedia):
        validate("video",mode,"Which direction?")
    with pytest.raises(InvalidMedia):
        validate("video",mode,"Which direction?\nA. Left\nB. left")
    q="Which direction?\nA. Left\nB. Right"
    assert validate("video",mode,q)==(q,"AB")
