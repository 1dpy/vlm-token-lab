from pathlib import Path
import pytest
import torch

from vlm_lab.head_report import build, read
from vlm_lab.head_study import head_maps, pick, region_masks, split
from vlm_lab.paired import local_top_two
from vlm_lab.qkv_trace import replay

ROOT = Path(__file__).resolve().parents[1] / "examples/heads"


def test_batched_ranking():
    g = torch.Generator().manual_seed(3)
    maps = torch.randn((10, 9, 64), generator=g)
    maps[0, 0] = 0
    masks = region_masks(maps)
    for a, b in zip(maps.reshape(-1, 64), masks.reshape(-1, 64), strict=True):
        assert b.nonzero().flatten().tolist() == local_top_two(a).tolist()
    assert pick(torch.zeros(10, 9)) == [0, 1, 2]


def test_head_deltas_have_no_nan_and_exclude_suffix():
    x = torch.zeros(2, 3, 5, 64)
    x[1, :, :2, 7] = 1
    x[1, :, 2, 12] = 1
    x[..., 3:, 0] = 100
    scores = head_maps(x, {"noun": slice(2, 3)})
    assert scores[0].eq(0).all() and scores.isfinite().all()
    assert scores[1].sum(-1).eq(0).all()
    assert scores[1].argmax(-1).eq(12).all() and scores[1].min().item() == -1


def test_causal_attention_and_kv_sharing():
    q = torch.zeros((1, 4, 3, 2))
    k = torch.zeros((1, 2, 3, 2))
    v = torch.arange(12).float().reshape(1, 2, 3, 2)
    cos = torch.ones(1, 3, 2)
    sin = torch.zeros_like(cos)
    _, weights, out, *_ = replay(q, k, v, cos, sin)
    assert weights.triu(1).eq(0).all()
    torch.testing.assert_close(weights.sum(-1), torch.ones(1, 4, 3))
    torch.testing.assert_close(out[0, 0, 0], v[0, 0, 0])
    torch.testing.assert_close(out[0, 1, 1], v[0, 0, :2].mean(0))
    torch.testing.assert_close(out[0, 3, 2], v[0, 1].mean(0))
    with pytest.raises(ValueError):
        replay(q[:, :3], k, v, cos, sin)


def test_calibration_and_split():
    dev, test = split()
    cal = read(ROOT / "calibration.json")
    raw = read(ROOT / "test.json")
    assert cal["layouts"] == dev[::2]
    scores = torch.tensor(cal["per_question"], dtype=torch.float64)
    assert scores.shape == (48, 10, 9)
    torch.testing.assert_close(scores.mean(0), torch.tensor(cal["scores"], dtype=torch.float64))
    assert pick(scores.mean(0)) == cal["head_ids_zero_based"] == raw["head_ids_zero_based"]
    assert len(test) == len(raw["scenes"]) == 48
    for s, scene in zip(test, raw["scenes"], strict=True):
        assert all(scene[k] == val for k, val in s.items())
        for a, b in (("square", "circle"), ("circle", "square")):
            m = scene["cases"][a]["methods"]
            assert m["swapped"]["keep"] == scene["cases"][b]["methods"]["focused"]["keep"]
            assert set(m["even"]["keep"]).isdisjoint(m["odd"]["keep"])


def test_qkv_trace():
    trace = read(ROOT / "trace.json")
    for c in trace["cases"].values():
        assert max(c["errors"].values()) <= 0.001
        dims = c["shapes"]
        assert dims["q"] == [1, 9, 86, 64]
        assert dims["k"] == dims["v"] == [1, 3, 86, 64]
        assert dims["hidden"] == dims["block_output"] == dims["concat"] == [1, 86, 576]
        assert dims["encoder"] == [1, 1024, 768] and dims["connector"] == [1, 64, 576]
        for i, h in enumerate(c["heads"]):
            assert h["kv"] == i // 3
            assert abs(h["total_mass"] - 1) < 0.001
            assert abs(sum(h["prob"]) - h["visual_mass"]) < 1e-6
            assert h["value0"] == c["heads"][i//3 * 3]["value0"]
            weighted = sum(x*y for x, y in zip(h["prob"], h["value0"], strict=True))
            assert abs(weighted - h["image_sum0"]) < 1e-6
            assert abs(h["output0"] - h["all_sum0"]) < 0.001


def test_report_regeneration():
    summary, html = build(ROOT)
    assert summary == read(ROOT / "summary.json")
    assert html == (ROOT / "index.html").read_text(encoding="utf-8")
    rows = {v["method"]: v for v in summary["rows"]}
    for c in summary["comparisons"]:
        assert c["fixed"] - c["broken"] == rows["focused"]["correct"] - rows[c["before"]]["correct"]
    assert rows["swapped"]["advantage_pp"] == -rows["focused"]["advantage_pp"]
