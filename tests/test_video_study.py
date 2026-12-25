import json
from pathlib import Path

import numpy as np
import pytest
import torch

from vlm_lab.order_probe import rotations, restore, summarize, END
from vlm_lab.video_study import flip_blocks, plan, MODES
from vlm_lab.evidence import make_plan


def test_rotation_mapping_and_original():
    q = "Which direction?\nA. Up\nB. Down\nC. Right"
    items = list(rotations(q, "ABC"))
    assert items[0] == (q + END, "ABC")
    assert items[1][0].splitlines()[1:4] == ["A. Down", "B. Right", "C. Up"]
    for _, order in items:
        assert restore([ord(x) for x in order], order, "ABC") == [65, 66, 67]
    with pytest.raises(ValueError):
        list(rotations(q, "AB"))
    with pytest.raises(ValueError):
        restore([1, 2], "AA", "AB")


def test_flip_twice_on_ragged_blocks():
    original = [1, 4, 7, 64, 128, 192, 256, 320, 384, 455, 509]
    rev, perm = flip_blocks(original)
    assert rev[:2] == [7, 61] and perm[:2] == [9, 10]
    restored, undo = flip_blocks(rev)
    assert restored == original
    assert [perm[i] for i in undo] == list(range(len(original)))
    with pytest.raises(ValueError):
        flip_blocks([2, 1])


def test_reverse_gap_vetoes_a_merge():
    visual = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    w = np.ones(4)
    # In the second scan, block 0 maps to original frame 1.
    base = make_plan(visual, w, w, (2, 1, 2), pairs=False, budget=2)
    alt = make_plan(visual, w, w, (2, 1, 2), pairs=False, budget=2,
                    reverse=([8., .1, 1., 1.], w))
    assert (3, 2, 1.) in base.links and (3, 2, 1.) not in alt.links
    assert alt.links == [(1, 0, 1.)]


def test_dual_at_fixed_k_is_equivariant_without_ties():
    rng = np.random.default_rng(51)
    v = torch.from_numpy(rng.random((512, 12))).float()
    q, b, qr, br = rng.random((4, 512))
    def rev(i):
        return (7-i//64)*64 + i%64
    f = make_plan(v, q, b, (8,8,8), budget=180, reverse=(qr, br))
    g = make_plan(v.view(8,64,-1).flip(0).reshape_as(v), qr, br, (8,8,8),
                  budget=180, reverse=(q, b))
    assert set(map(rev, f.kept)) == set(g.kept)
    assert {tuple(map(rev, s)) for s in f.swaps} == set(g.swaps)
    assert {(rev(a), rev(b)) for a,b,_ in f.links} == {(a,b) for a,b,_ in g.links}
    assert f.links and f.swaps


def test_paired_ablation_controls():
    rng = np.random.default_rng(31)
    v = torch.from_numpy(rng.random((512, 8))).float()
    a, b, c, d = rng.random((4,512))
    f = {m:plan(m, v, (a,b), (c,d)) for m in MODES if m!="full"}
    assert len({len(x.kept) for x in f.values()}) == 1
    for m in ("single","dual_single"):
        y = m.removesuffix("single")
        combo = f[y.rstrip("_") or "joint"]
        assert f[m].kept == f[y+"merge"].kept
        assert f[y+"pair"].kept == combo.kept
        assert f[y+"pair"].swaps == combo.swaps
        assert not f[y+"pair"].links and not f[y+"merge"].swaps
    with pytest.raises(ValueError):
        plan("dual", v, (a,b), None)
    assert not np.array_equal(f["dual"].score, f["joint"].score)


def test_order_control_replays_development():
    root = Path("examples/order-dev")
    data = json.loads((root/"records.json").read_text())
    old = json.loads(Path("examples/paired-media/records.json").read_text(encoding="utf8"))
    assert len(data) == 12 and summarize(data) == json.loads((root/"summary.json").read_text())
    for i,row in enumerate(data):
        for j,view in enumerate(row["views"]):
            ref = old[2*i+j]
            assert ref["source"] == row["source"]
            assert view["ordered"][0] == ref["results"]["full"]["logits"]
            assert len(view["ordered"]) == len(view["backwards"]) == len(row["choices"])
