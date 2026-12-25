import json
from pathlib import Path

import numpy as np
import pytest
import torch

from vlm_lab.benchmark import clean, calibrate
from vlm_lab.gqa import make_pairs
from vlm_lab.llava import capture, shrink, square
from vlm_lab.policy import Policy, neighbors, merge, select, visionzip, uniform, question_score
from vlm_lab.results import contrast, summarize


def test_question_rows():
    q = torch.tensor([[[[1., 0.], [0., 1.]]]])
    keys = torch.tensor([[[[1., 0.], [0., 0.], [0., 1.]]]])
    score = question_score(q, keys, torch.tensor([0., 1., 0.]), Policy(prior=0.))
    assert score[0] == score[2] > score[1]
    assert torch.allclose(score.sum(), torch.tensor(1.))
    assert question_score(q, keys, torch.tensor([0., 1., 0.]), Policy(prior=1.))[1] == 1.


def test_threshold_and_bounds():
    s = torch.zeros(576)
    s[575] = .6
    s[1] = .4
    assert select(s, Policy(minimum=1, mass=.6)).tolist() == [575]
    assert select(s, Policy(minimum=1, mass=.7)).tolist() == [1, 575]
    assert len(select(s, Policy())) == 64
    assert len(select(torch.ones_like(s), Policy(mass=1))) == 320
    assert select(torch.ones_like(s), Policy(), 3).tolist() == [0, 1, 2]
    with pytest.raises(ValueError):
        select(s, Policy(), 0)


def test_calibration():
    scores = torch.ones((12, 576))
    assert len(select(scores[0], calibrate(scores))) == 192


def test_no_row_wrap_or_double_assignment():
    f = torch.ones((576, 2))
    kept = torch.tensor([23, 25])
    dest, w = neighbors(f, kept, .65)
    assert int(dest[24]) == 1 and w[24] > 0
    assert w[23] == w[25] == w[575] == 0
    assert w[0] > 0 and dest[0] == 1


def test_fusion_is_bounded():
    z = torch.zeros((576, 2))
    z[0, 0], z[1, 0], z[24, 1], z[25, 0] = 1., 1., 1., 1.
    h = torch.zeros((576, 2))
    h[0], h[1], h[25], h[24] = torch.tensor([[2.,2.], [3.,1.], [5.,3.], [10.,10.]])
    value, n = merge(h, z, torch.tensor([0]), Policy())
    assert int(n) == 2
    assert torch.allclose(value, torch.tensor([[2.5, 2.]]))
    value, n = merge(h, z, torch.tensor([24]), Policy())
    assert n == 0 and torch.equal(value, h[[24]])


def test_visionzip_budget_and_context_mean():
    f = torch.arange(577.).unsqueeze(1)
    attention = torch.arange(576.)
    metric = torch.ones(576, 1)
    z, anchors = visionzip(f, attention, metric, 8)
    assert len(z) == 8 and len(anchors.unique()) == 7
    assert z[0] == f[0] and torch.equal(z[1:7], f[-6:])
    assert z[-1] == f[1] + f[2:-6].mean()


@pytest.mark.parametrize("k", [1, 23, 64, 185, 320, 575, 576])
def test_grid(k):
    ids = uniform(k, "cpu")
    assert len(ids.unique()) == k and ids.min() >= 0 and ids.max() < 576


def test_cache_alignment():
    from transformers import DynamicCache
    c = DynamicCache()
    h = torch.arange(2*9*4).view(1, 2, 9, 4)
    for layer in range(3):
        c.update(h, h+3, layer)
    idx = torch.tensor([0, 1, 5, 7, 8])
    shrink(c, idx, 2)
    for layer in c.layers[:2]:
        assert torch.equal(layer.keys, h[:, :, idx])
        assert torch.equal(layer.values, h[:, :, idx]+3)
    assert c.layers[2].keys.size(-2) == 9


def test_capture_removed_even_on_error():
    block = torch.nn.Identity()
    with pytest.raises(RuntimeError):
        with capture(block) as saved:
            block(12)
            raise RuntimeError()
    block(13)
    assert saved[block] == 12


def test_padding():
    from PIL import Image
    im = square(Image.new("RGB", (5, 2), "red"))
    assert im.size == (5, 5)
    assert im.getpixel((0, 0)) == (122, 116, 104)
    assert im.getpixel((0, 1)) == (255, 0, 0)


def test_disjoint_boxes():
    data = {str(i): dict(imageId="7", annotations={"question":{"0":str(i)}}, question="where?",
                         answer="blue", types={"structural":"query"}) for i in range(2)}
    graph = {"7": dict(width=100, height=50, objects={
        str(i): dict(x=i*20, y=0, w=20, h=10) for i in range(2)})}
    assert make_pairs(data, graph, 1)[0]["image"] == "7"
    graph["7"]["objects"]["1"]["x"] = 19
    with pytest.raises(ValueError):
        make_pairs(data, graph, 1)


def test_clean_and_paired_bootstrap():
    assert clean(" The  RED car.  ") == "red car"
    assert clean("Yes, blue") != clean("Yes")
    a, b = np.array([1, 0, 1, 1]), np.array([0, 1, 0, 0])
    report = contrast(a, b, np.array([[0, 0], [1, 1]]))
    assert report["gain"] == 3 and report["loss"] == 1 and report["pp"] == 50


def test_saved_results():
    root = Path("examples/gqa")
    if not root.exists():
        pytest.skip("no archived records")
    def load(key):
        return json.loads((root/(key+".json")).read_text(encoding="utf8"))
    assert summarize(load("design"),load("records"),load("timing")) == load("summary")
