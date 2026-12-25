import numpy as np
import pytest
import torch
from vlm_lab.evidence import Settings, make_plan, contrast, apply_plan


def test_rescue_at_same_budget_and_protect_difference():
    f = torch.eye(8)
    f[1] = f[0]
    p = [9., .1, 5., 2., 2., 1., 2., 3.]
    args = (f, p, np.ones(8), (1, 2, 4), Settings(reserve=.5, max_loss=1))
    base = make_plan(*args, budget=3, pairs=False)
    out = make_plan(*args, budget=3)
    assert 0 in base.kept and 1 not in base.kept
    assert len(out.kept) == 3 and {0, 1} <= set(out.kept)
    assert out.swaps == [(0, 1, next(iter(set(base.kept)-set(out.kept))))]
    assert not base.links and not out.links
    assert torch.equal(apply_plan(f, out), f[out.kept])
    guarded = make_plan(f, p, np.ones(8), (1,2,4), Settings(reserve=.5), budget=3)
    assert guarded.kept == base.kept and not guarded.swaps


def test_only_similar_and_aligned_neighbors_merge():
    f = torch.tensor([[1., 0.], [3., 0.], [0., 1.], [0., 2.]])
    plan = make_plan(f, np.ones(4), np.ones(4), (1, 2, 2), budget=1)
    assert plan.links == [(1, 0, 1.)]
    assert torch.allclose(apply_plan(f, plan), torch.tensor([[1.5, 0.]]))


def test_temporal_protection_only_for_adjacent_frames():
    z = torch.eye(12)
    z[4] = z[8] = z[0]
    p = np.array([10, 4, 3, 2, .2, 6, 2, 2, .1, 7, 3, 2])
    args = (z, p, np.ones(12), (3, 2, 2), Settings(reserve=.5,max_loss=1))
    plan = make_plan(*args, budget=6)
    assert plan.swaps and (0, 4) == plan.swaps[0][:2]
    assert not make_plan(*args, budget=6, temporal=False).swaps
    assert all(0 <= i < 12 for i in plan.kept)


def test_no_pair_with_identical_prompt():
    q = np.arange(1, 17)
    plan = make_plan(torch.ones(16, 2), q, 3*q, (2, 2, 4), budget=8)
    assert not plan.swaps and np.allclose(plan.response, 0)
    assert np.allclose(plan.score.sum(), 1)


def test_multiple_frames_allocation_and_ownership():
    rng = np.random.default_rng(36)
    for frames in (1, 2, 4, 8):
        n = 64*frames
        z = torch.from_numpy(rng.random((n, 8))).float()
        for budget in (frames, n//3, n, None):
            plan = make_plan(z, rng.random(n), rng.random(n), (frames, 8, 8), budget=budget)
            k = len(plan.kept)
            if budget is not None:
                assert k == budget
            assert plan.kept == sorted(set(plan.kept))
            assert {i//64 for i in plan.kept} == set(range(frames))
            assert len(plan.swaps) <= int(k*.15)
            original = (set(plan.kept) - {b for _,b,_ in plan.swaps}) | {c for _,_,c in plan.swaps}
            mass = plan.score[sorted(original)].sum()
            assert plan.score[plan.kept].sum() >= .99*mass - 1e-8
            assert len({src for src, _, _ in plan.links}) == len(plan.links)
            assert all(a in plan.kept and b in plan.kept and c not in plan.kept for a,b,c in plan.swaps)
            for a, b, w in plan.links:
                assert a not in plan.kept and b in plan.kept and w >= .6
                assert abs(plan.response[a]-plan.response[b]) <= .3


def test_invalid_inputs():
    with pytest.raises(ValueError):
        make_plan(torch.eye(4), np.ones(4), np.ones(4), (2, 1, 2), budget=1)
    with pytest.raises(ValueError):
        contrast([np.nan, 1], [1, 1], 2)
    with pytest.raises(ValueError):
        Settings(protect_gap=.2, merge_gap=.5)
    with pytest.raises(ValueError):
        make_plan(torch.eye(4), np.ones(4), np.ones(4), (2, 2, 2))
