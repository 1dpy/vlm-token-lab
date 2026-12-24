import json
from pathlib import Path

import pytest
import torch

from vlm_lab.spatial import SEED, SHAPES, normalize, rank_positions, render, scenes
from vlm_lab.spatial_report import compare, page, summarize

ROOT = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def record():
    return json.loads((ROOT / "spatial.json").read_text(encoding="utf-8"))


def test_layouts_are_balanced_and_nonoverlapping():
    specs = list(scenes())
    assert specs == list(scenes(SEED))
    assert specs != list(scenes(SEED + 1))
    assert len(specs) == 48
    for a, b in zip(specs[::2], specs[1::2]):
        assert a["size"] == 96 and b == {**a, "size": 192}
        (x, y), (u, v) = a["centers"].values()
        assert max(abs(x-u), abs(y-v)) >= 200
        assert all(96 <= n <= 416 for n in [x, y, u, v])
        assert a["circle"] != a["square"]
    assert len({tuple(s["centers"]["square"]) for s in specs}) == 24


def test_delta_uses_only_noun_and_prefix():
    attention = torch.ones((2, 5, 64))
    attention[:, 2, 17] = 4
    spans = {"noun": slice(2, 3)}
    kept, delta = rank_positions(attention, spans)
    assert abs(delta.sum()) < 1e-6 and delta.argmax().item() == 17
    assert 17 in kept["delta"] and (delta < 0).sum() == 63
    attention[:, :2] *= 2
    attention[:, 3:] *= 0.01
    torch.testing.assert_close(rank_positions(attention, spans)[1], delta)
    with pytest.raises(ValueError):
        normalize(torch.zeros(64))
    with pytest.raises(ValueError):
        rank_positions(torch.ones((1, 5, 63)), spans)


def test_record_matches_masks_and_fusion(record):
    assert len(record["scenes"]) == 48
    for spec, scene in zip(scenes(), record["scenes"], strict=True):
        assert all(scene[key] == val for key, val in spec.items())
        assert render(spec)[1] == scene["pixel_counts"]
        for shape in SHAPES:
            case = scene["cases"][shape]
            opts = case["methods"]
            other = "square" if shape == "circle" else "circle"
            assert opts["swapped"]["keep"] == scene["cases"][other]["methods"]["delta"]["keep"]
            assert opts["even"]["keep"] == [i for i in range(64) if i not in opts["odd"]["keep"]]
            assert opts["delta"]["keep"] == opts["fused"]["keep"]
            assert len(case["delta"]) == 64 and abs(sum(case["delta"])) < 1e-5
            assert len(case["owners"]) == 64
            for i, owner in enumerate(case["owners"]):
                if i in opts["delta"]["keep"]:
                    assert i == owner
                elif owner != -1:
                    assert owner in opts["delta"]["keep"]
                    assert max(abs(i // 8 - owner // 8), abs(i % 8 - owner % 8)) == 1
            for first in range(0, 64, 2):
                if first // 8 % 2:
                    continue
                block = {first, first+1, first+8, first+9}
                for method in ("even", "odd", "local", "noun", "delta"):
                    assert len(block.intersection(opts[method]["keep"])) == 2
                best = sorted(block, key=lambda i: (-case["delta"][i], i))[:2]
                assert set(best) == block.intersection(opts["delta"]["keep"])


def test_artifacts_and_trace(record):
    stats = summarize(record)
    assert stats == json.loads((ROOT / "spatial.summary.json").read_text(encoding="utf-8"))
    assert page(record, stats) == (ROOT / "spatial.html").read_text(encoding="utf-8")
    for t in record["trace"]:
        assert t["question_to_image"] == [9, len(t["question_tokens"]), 64]
        assert t["visual_vectors"] == [64, 576] and t["kept_vectors"] == [32, 576]
        assert t["compressed_ids"][1] == t["input_ids"][1] - 32
    for result in stats["comparisons"]:
        scores = {r["method"]: r["correct"] for r in stats["tables"]["all"]}
        change = scores[result["after"]] - scores[result["before"]]
        assert change == result["fixed"] - result["broken"]
    with pytest.raises(ValueError):
        summarize({"scenes": record["scenes"][:-1]})
    with pytest.raises(ValueError):
        compare(record["scenes"][:1], "delta", "fused")
    assert compare(record["scenes"], "noun", "noun", repeats=10)["interval_pp"] == [0, 0]
