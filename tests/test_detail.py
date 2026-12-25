import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from vlm_lab.detail import protect, relink, DetailGuide
from vlm_lab.detail_head import normalize, probability, visible_area
from vlm_lab.detail_results import audit, load, read, summarize
from vlm_lab.evidence import make_plan
from vlm_lab.fit_detail import objective
from vlm_lab.detail_data import N_FIT,N_HOLD


def test_visible_area_counts_actual_pixels_with_odd_padding():
    for size in [(500,374),(501,372),(117,403),(3,170),(400,400)]:
        real=visible_area(size)
        assert real.shape==(576,) and real.min()>=0 and real.max()<=1
        assert real.mean()==pytest.approx(min(size)/max(size))
    assert visible_area((500,374)).reshape(24,24)[0].sum()==0


def test_geometry_standardization_and_zero_padding():
    x=torch.ones((576,256))
    area=visible_area((640,360))
    z=normalize(x,torch.tensor(area))
    assert torch.isfinite(z).all() and z.abs().max()<1e-4
    p=probability(z,area,[0]*256)
    assert p.sum()==pytest.approx(1.) and not p[area==0].any()
    with pytest.raises(ValueError):
        probability(z,area,[1])
    with pytest.raises(ValueError):
        normalize(x.T,torch.tensor(area))


def test_quarter_inclusive_not_extra_budget():
    order=np.arange(576,dtype=float)
    kept=list(range(376,576))
    area=np.ones(576)
    protected,ids=protect(kept,order,area,np.arange(576,0,-1,dtype=float))
    assert len(ids)==50 and set(ids)<=set(protected)
    assert len(set(protected))==200 and len(set(protected)-set(kept))==50
    area[:550]=0
    protected,ids=protect(kept,order,area,np.ones(576))
    assert set(range(550,576))<=set(protected) and len(ids)==26 and len(protected)==200
    with pytest.raises(ValueError):
        protect(kept,order,area,np.full(576,np.nan))
    with pytest.raises(ValueError):
        protect([1,1],order,area)


def test_relink_matches_old_rule_when_no_blank():
    visual=torch.rand(576,16,generator=torch.Generator().manual_seed(17))
    rng=np.random.default_rng(51)
    q,ref=rng.random((2,576))
    plan=make_plan(visual,q,ref,(1,24,24),budget=173)
    assert plan.links==relink(visual,plan,plan.kept,np.ones(576))
    p=DetailGuide(ref,np.ones(576),"content").select(visual,torch.tensor(q),173)
    assert p.kept==plan.kept and p.links==plan.links


def test_assignment_removes_blank_sources_and_holds_keep_fixed():
    z=torch.ones(576,32)
    area=visible_area((640,360))
    m=np.ones(576)
    q=torch.linspace(.2,1,576)
    plans=[DetailGuide(m,area,mode,m).select(z,q,191) for mode in ("guard","drop")]
    a,b=plans
    assert a.kept==b.kept and a.swaps==b.swaps and a.links and not b.links
    assert all(area[i]>0 for i in a.kept)
    assert all(area[i]>0 and i not in a.kept and j in a.kept for i,j,s in a.links)
    with pytest.raises(ValueError):
        DetailGuide(m,area,"guard").select(z,q,191)


def test_grounding_loss_discriminates_which_question_was_asked():
    x=torch.zeros(2,576,256)
    y=torch.zeros(2,576)
    x[0,50,0]=x[1,130,0]=1.
    y[0,50]=y[1,130]=1.
    area=torch.ones_like(y)
    w=torch.zeros(256)
    w[0]=1.
    assert objective(x,y,area,w)<objective(x,y.flip(0),area,w)
    assert objective(x,y,area,w)<objective(x,y,area,-w)


def test_bootstrap_images_and_discordances():
    def entry(i):
        return {"k":200,"small":i%2==0,"modes":{
            m:dict(correct=(m=="guard" and i%2==0),kept=[1],blank=0,coverage=.75 if m=="guard" else .25,
                   links=[]) for m in ("full","joint","content","guard","other","drop")}}
    pairs=[dict(rows=[entry(i),entry(i+1)]) for i in range(0,8,2)]
    stats=summarize(pairs)["contrasts"]["guard-content"]
    assert stats["all"]["accuracy"]=={"pp":50.,"ci":[50.,50.]}
    assert stats["small"]["gain"]==4 and stats["larger"]["gain"]==0
    assert stats["small"]["coverage"]["pp"]==50.


def test_detail_readout_and_design():
    head=read(Path("examples/detail/head.json"))
    assert len(head["weights"])==256 and np.isfinite(head["weights"]).all()
    assert len(head["fit"])==N_FIT and head["loss"]["final"]<head["loss"]["initial"]
    original=read(Path("examples/gqa/design.json"))
    assert head["config"]==original["config"]
    for key in ("image","sha256"):
        assert set(x[key] for x in head["fit"]).isdisjoint(x[key] for x in original["sample"])


def verify_archive(phase):
    folder=Path("examples/detail")/phase
    design,pairs=read(folder/"design.json"),load(folder)
    head=folder.parent/"head.json"
    audit(design,pairs,head)
    assert len(pairs)==(24 if phase=="dev" else N_HOLD)
    assert summarize(pairs)==read(folder/"summary.json")
    broken=copy.deepcopy(pairs)
    broken[0]["rows"][0]["modes"]["drop"]["kept"].pop()
    with pytest.raises(ValueError):
        audit(design,broken,head)


def test_dev_archive():
    verify_archive("dev")


def test_hold_archive():
    verify_archive("hold")


def test_archive_separation_and_frozen_files():
    from vlm_lab.detail_results import digest
    folder=Path("examples/detail")
    a,b=[read(folder/phase/"design.json") for phase in ("dev","hold")]
    assert a["methods"]==b["methods"]
    for name,data in a["methods"].items():
        assert digest(Path("vlm_lab")/name)==data
    assert a["weights"]==b["weights"]==digest(folder/"head.json")
    assert not {x["image"] for x in a["inputs"]} & {x["image"] for x in b["inputs"]}


def test_reserve_uses_the_submitted_question_only():
    from types import SimpleNamespace
    from vlm_lab.detail import LiveGuide
    z=torch.ones(576,16)
    q=torch.ones(576)
    m=np.ones(576)
    features=torch.zeros(576,256)
    fake=SimpleNamespace(area=np.ones(576),maps=features)
    live=LiveGuide(m,fake,[1.]+[0.]*255)
    features[500,0]=4.
    plan_a=live.select(z,q,160)
    assert 500 in plan_a.kept and live.reserved[0]==500
    features[500,0]=0.
    features[400,0]=4.
    plan_b=live.select(z,q,160)
    assert 400 in plan_b.kept and live.reserved[0]==400
    assert plan_a.kept!=plan_b.kept
