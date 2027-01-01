"""R35 algorithm, numeric replay and anti-leakage checks, CPU only."""
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest
import torch
from vlm_lab.adaptive_retention import allocate, anchors
from vlm_lab.selective_evidence import select
from vlm_lab.r35_results import (PUBLIC, STUDY, TIMED, effects, gates, isolation, load,
                                 order, predictions, fingerprint, verify)
from vlm_lab.r35_dev import decide


def test_tile_coverage_and_deterministic_ties():
    r = torch.ones(256)
    v = torch.ones(256,16)
    assert torch.equal(allocate(v,r),select(r))
    assert torch.equal(allocate(v,r,r),select(r))
    assert len(set(anchors(r).tolist()))==16


def test_near_duplicate_loses_to_missing_evidence():
    r = torch.arange(256).float()
    v = torch.eye(256)
    assert torch.equal(allocate(v,r),select(r))
    v[254] = v[255]
    assert 254 not in allocate(v,r)
    v[254] = v[63]  # far-away matching patch should not count
    assert 254 in allocate(v,r)


def test_contrast_bonuses_only_unrepresented_response():
    v = torch.eye(256)
    r = torch.arange(256).float()
    background = r.clone()
    background[200] = 0
    assert 200 not in allocate(v,r)
    assert 200 in allocate(v,r,background)
    v[200] = v[251]
    assert 200 not in allocate(v,r,background)


@pytest.mark.parametrize('seed',[2,4,7])
def test_all_anchors_and_exact_budget(seed):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(256,32,generator=g)
    r = torch.rand(256,generator=g)
    fixed = set(anchors(r).tolist())
    assert fixed<=set(select(r).tolist())
    for b in (None, torch.rand(256,generator=g)):
        idx = allocate(v,r,b).tolist()
        assert len(idx)==32 and idx==sorted(set(idx)) and fixed<=set(idx)
    with pytest.raises(ValueError):
        allocate(v,r[:254])


def test_rotation_in_each_image():
    for i in range(48):
        for j in range(3):
            assert set(order(i,t)[j] for t in range(3))==set(TIMED)
    for t in range(3):
        counts=Counter(order(i,t) for i in range(48))
        assert len(counts)==6 and set(counts.values())=={8}


def test_development_cannot_be_overruled_by_test():
    dev=decide(load(PUBLIC/'dev.json'))
    assert dev['method']=='contrast' and not dev['improved']
    y=np.array([[1,0],[0,1]]*4)
    toy=effects(y,dict(candidate=y,r34=1-y,full=y,drop=y))
    speed=dict(delta={'candidate-full':dict(pct=30,ci=[20,40]),'candidate-r34':dict(pct=1)})
    assert not all(gates(dev,toy,speed).values())
    assert all(gates(dict(improved=True),toy,speed).values())
    speed['delta']['candidate-r34']['pct']=-3.01
    assert not all(gates(dict(improved=True),toy,speed).values())


@pytest.mark.parametrize('key',['source','qid','sha','stem','y'])
def test_reject_repeated_sources_or_unbalanced_pairs(key):
    fresh=load(PUBLIC/'inputs.json')
    dev=load(PUBLIC/'dev.json')
    row=fresh['rows'][0]
    if key=='stem':
        row[key]=dev[0][key]
    elif key=='y':
        row['sources'][0][key]=row['sources'][1][key]
    else:
        row['sources'][0][key]=dev[0][key]
    with pytest.raises(ValueError):
        isolation(fresh,dev)


def test_guard_ablation_and_timing():
    records=load(STUDY/'confirm.json')[:1]
    rows=load(PUBLIC/'inputs.json')['rows'][:1]
    token=fingerprint(STUDY/'plan.json')
    rec=records[0]
    for k in ('tag','fallbacks','anchors'):
        tmp=deepcopy(rec)
        tmp[k]=[] if k=='anchors' else 1
        with pytest.raises(ValueError):
            predictions(rows,[tmp],token)
    rec['scores']['drop']['counts']=[1,1]
    with pytest.raises(ValueError):
        predictions(rows,records,token)


def test_independent_replay():
    result=verify()
    assert result['scores']['n']==384
    assert result['speed']['calls']==432
    assert result['adopt'] is False
    assert sum(result['replacements']['histogram'])==384
