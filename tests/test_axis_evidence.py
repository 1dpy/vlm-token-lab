"""R36 invariants. No weights, network or training data needed."""
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest
import torch

from vlm_lab.axis_evidence import allocate, anchors, direction, roles
from vlm_lab.r36_results import (PUBLIC, TIMED, compare, exact, fingerprint, gates,
                                isolation, load, order, resample, validate_image, verify)


@pytest.mark.parametrize('text,axis,words',[
    ('Is the black van left of the bus?', 'x', [['black','van'],['bus']]),
    ('Is the pin right of his hat?', 'x', [['pin'],['his','hat']]),
    ('Is a red flag above the door?', 'y', [['red','flag'],['door']]),
    ('Is the bird below a lamp?', 'y', [['bird'],['lamp']]),
    ('Is a flower on the left?', 'x', [['flower']]),
    ('Is the dog at the bottom of the picture?', 'y', [['dog']]),
    ('Is it above the house?', 'y', [['house']])])
def test_lexical_boundaries(text,axis,words):
    a, parts = roles(text,direction(text))
    assert a==axis
    assert [[text[i:j] for i,j in p] for p in parts]==words


@pytest.mark.parametrize('text',['Is the leaf bright?', 'Is the left shoe above a book?', 'Is the door open?'])
def test_do_not_route_ambiguous_or_unrelated(text):
    assert direction(text) is None


@pytest.mark.parametrize('horizontal',[True,False])
@pytest.mark.parametrize('n',[1,2])
def test_protect_both_sides_and_refill(horizontal,n):
    ids = torch.arange(256)
    side = (ids%16 if horizontal else ids//16)>=8
    r = torch.linspace(0,1,256)+2*side
    # Identical role scores force duplicate choices across two entities.
    words = (r+side*10).expand(n,-1)
    kept,slots = allocate(r,words,side,True)
    base,other = allocate(r,words,side,False)
    assert side[other].all() and side[slots].sum()==4
    assert not torch.equal(kept,base)
    assert len(set(slots.tolist()))==8//n
    assert len(kept)==32 and (kept[1:]>kept[:-1]).all()
    assert set(anchors(r).tolist())<=set(kept.tolist())
    assert set(slots.tolist()).isdisjoint(anchors(r).tolist())
    assert set(slots.tolist())<=set(kept.tolist())


def test_refill_can_keep_the_same_positions():
    # Both halves already represented in the last row, even without protection.
    r = torch.linspace(0,1,256)
    side = torch.arange(256)%16>=8
    words = (r+10*side)[None]
    a,protected = allocate(r,words,side,True)
    b,unprotected = allocate(r,words,side,False)
    assert not torch.equal(protected,unprotected) and torch.equal(a,b)


def test_support_is_not_a_left_or_right_answer_hint():
    # Given the same scores the routing operates on an axis, not on yes/no polarity.
    g = torch.Generator().manual_seed(24)
    r = torch.rand(256,generator=g)
    words = torch.rand((2,256),generator=g)
    half = torch.arange(256)%16>=8
    forward,_ = allocate(r,words,half,True)
    reverse,_ = allocate(r,words.flip(0),~half,True)
    assert torch.equal(forward,reverse)


def test_strata_and_paired_sign_test():
    labels=[(0,0),(1,1),(0,1),(0,0),(0,1),(1,1)]
    draws=resample(labels,3601)
    assert draws.shape==(10000,6)
    assert all(Counter(labels[i] for i in row)==Counter(labels) for row in draws[:100])
    assert exact(0,0)==1 and exact(3,3)==1 and exact(6,0)==exact(0,6)==.03125
    a=np.ones(6,dtype=int)
    b=1-a
    assert compare(a,b,draws)==dict(fixed=6,broken=0,pp=100.,ci=[100.,100.],p=.03125)


def test_timing_order_balanced():
    for i in range(48):
        for col in range(3):
            assert {order(i,t)[col] for t in range(3)}==set(TIMED)
    for t in range(3):
        assert sorted(Counter(order(i,t) for i in range(48)).values())==[8]*6


@pytest.mark.parametrize('field',['source','qid','stem','sha'])
def test_reject_duplicate_sources(field):
    data=load(PUBLIC/'inputs.json')
    data['rows'][0][field]=data['rows'][1][field]
    with pytest.raises(ValueError):
        isolation(data)


def test_reject_slot_and_control_drift():
    inputs=load(PUBLIC/'inputs.json')['rows']
    values=load(PUBLIC/'confirm.json')
    tag=fingerprint(PUBLIC/'plan.json')
    for i,x in enumerate(inputs):
        if x['group']==6:
            v=deepcopy(values[i])
            slots=v['scores']['axis']['slots']
            slots[0],slots[2]=slots[2],slots[0]
            with pytest.raises(ValueError):
                validate_image(x,v,tag,2)
            break
    else:
        pytest.fail('No horizontal record')
    i=next(i for i,x in enumerate(inputs) if x['group']==8)
    values[i]['scores']['axis']['z'][0]+=1
    with pytest.raises(ValueError):
        validate_image(inputs[i],values[i],tag,0)


def test_archived_gates():
    report=verify()
    groups=report['groups']
    assert groups['relations']['n']==384 and groups['directions']['n']==480
    assert groups['control']['changes']['r34']['changed']==0
    assert report['speed']['calls']==432
    assert report['adopt']==all(gates(groups,report['speed']).values())
    modified=deepcopy(report['speed'])
    modified['delta']['axis-r34']['pct']=-3.1
    assert not gates(groups,modified)['overhead']
