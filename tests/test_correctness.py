"""Invariants for R29. Runs without assets, private weights or a GPU."""
import numpy as np
import pytest
import torch

from vlm_lab.correctness import masks
from vlm_lab.r27_cache import prompt
from vlm_lab.r29_data import held,stem,take
from vlm_lab.r29_fit import centered,uncertainty,fit,features,score,digest,data_for
from vlm_lab.r29_results import interval,rotations,difference,historical


def test_answer_independent_split():
    x={"question":"  What   HAPPENS ? ","options":["a","b","c"],"answer_id":1}
    y=dict(x,answer_id=2,question="what happens ?")
    assert stem(x)==stem(y) and held(x)==held(y)
    rows={str(i):[x]*9 for i in range(9)}
    assert [r["name"] for r in take(rows,3)]==[r["name"] for r in take(dict.fromkeys(rows,[y]*9),3)]
    assert len(take(rows,1)[0]["questions"])==6
    with pytest.raises(ValueError):
        data_for("test",None)


def test_option_mask_excludes_letters():
    from types import SimpleNamespace
    q,opts="Which one?",["blue","dark grey","two"]
    text=prompt(q,opts)[0]
    class Tok:
        def decode(self,*a,**k):
            return text
        def __call__(self,s,**kwargs):
            return SimpleNamespace(input_ids=list(range(len(s))),offset_mapping=[(i,i+1) for i in range(len(s))])
    n,w=masks(Tok(),torch.arange(len(text)),slice(None),q,opts)
    assert n==len(q) and torch.allclose(w.sum(1),torch.ones(3))
    assert ["".join(c for c,x in zip(text,row) if x) for row in w]==opts


def test_gate_decays_and_ignores_offsets():
    b=np.array([[1.,1.,0.],[4.,1.,0.]])
    assert np.allclose(uncertainty(b).ravel(),[1,.25])
    assert np.allclose(uncertainty(b+75),uncertainty(b))


def test_shared_weights_permutation_and_batch():
    rng=np.random.default_rng(29)
    d={k:rng.normal(size=(7,3,4)) for k in ("context","kept","omitted")}
    p=dict.fromkeys(d,1.)
    p["w_correct"]=rng.normal(size=12)
    d["base"]=rng.normal(size=(7,3))
    result=score(d,"correct",p)
    assert np.allclose(result[0],score({k:v[0] for k,v in d.items()},"correct",p))
    assert np.allclose(result[:,::-1],score({k:v[:,::-1] for k,v in d.items()},"correct",p))
    assert np.allclose(result.mean(1),d["base"].mean(1))


def test_learning_changes_with_supervision():
    x=centered(np.tile(np.arange(3.)[None,:,None],(16,1,1)))
    b=np.zeros((16,3))
    y=np.full(16,2)
    w=fit(x,b,y,.1,True)
    assert w[0]>0 and fit(x,b,2-y,.1,True)[0]<0
    assert digest({"w":w})!=digest({"w":-w})


def test_wrong_to_wrong_is_neither_gain_nor_loss():
    a=np.array([1,0,1,0])
    b=np.array([2,2,0,0])
    p=difference(a,b,a,np.zeros(4))
    assert (p["gain"],p["loss"],p["wrong_switch"],p["changed"])==(1,1,1,3)
    assert p["loss_copies_full"]==1


def test_cluster_whole_sources():
    assert interval(np.array([[1],[1],[1],[-1]]),[3,1])==[[-100.,100.]]
    with pytest.raises(ValueError):
        interval(np.ones((4,1)),[1,1])


def test_rotations_restore_answer_coordinates():
    def scores(k):
        return dict.fromkeys(("correct","retain"),np.eye(3)[k].tolist())
    row=dict(scores=scores(0),turns=[scores(2),scores(1)])
    metrics=rotations([row],np.array([0]),[1])
    assert metrics["correct"]["all_right"]==metrics["retain"]["stable"]==1


def test_r28_is_separate():
    p=historical("video")
    assert (p["n"],p["gain"],p["loss"],p["loss_copies_full"])==(710,31,33,24)
    assert historical("objects")["n"]==176


def test_original_record_pairs():
    from vlm_lab.r29_check import audit
    r=audit()
    assert (r["r28"],r["r29"],r["unseen"],r["same_menu"])==(394,504,283,507)
    assert r["both_wrong"]-r["same_error"]==66


def test_interactive_three_options():
    from vlm_lab.studio_io import validate,InvalidMedia
    q="What moved?\nA. Pen\nB. Spoon"
    for mode in ("correct","correct_only"):
        assert validate("video",mode,q+"\nC. Paper")[1]=="ABC"
        for tail in ("","\nC. pen","\nC. Cat\nD. Cup"):
            with pytest.raises(InvalidMedia):
                validate("video",mode,q+tail)
