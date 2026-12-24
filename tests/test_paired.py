import json
from collections import Counter
from pathlib import Path

import pytest
import torch

from vlm_lab.paired import METHODS, SHAPES, choose, local_top_two, render_scene, scenes
from vlm_lab.paired_report import correct, coverage, page, summary


def test_balance_and_masks():
    specs = list(scenes())
    assert len({s["id"] for s in specs}) == 48
    rendered = set()
    for spec in specs:
        image, counts = render_scene(spec)
        rendered.add(hash(image.tobytes()))
        assert spec["circle"] != spec["square"]
        assert sum(counts["square"]) == 160**2
        assert 19900 < sum(counts["circle"]) < 20300
        assert not any(a and b for a, b in zip(*counts.values()))
    assert len(rendered) == 48
    for k in SHAPES:
        assert set(Counter(s[k] for s in specs).values()) == {12}
    assert set(Counter(s["square_side"] for s in specs).values()) == {12}


def test_instruction_does_not_affect_other_methods():
    a = torch.zeros(2, 3, 64)
    a[:, 0, 32:] = 0.9
    a[:, 1, :32] = 0.2
    spans = {"full": slice(0, 3), "body": slice(0, 2), "noun": slice(1, 2)}
    initial = choose(a, spans)
    a[:, 2, :32] = 1
    result = choose(a, spans)
    assert initial["full"] != result["full"]
    assert result["body"] == list(range(32, 64))
    assert result["noun"] == list(range(32))
    assert all(result[k] == initial[k] for k in METHODS if k != "full")
    assert all(len(set(x)) == 32 and x == sorted(x) for x in result.values())


def test_local_order_and_quota():
    expected = [i for i in range(64) if i // 8 % 2 == 0]
    assert local_top_two(torch.ones(64)).tolist() == expected
    assert local_top_two(torch.arange(64)).tolist() == [i + 8 for i in expected]


@pytest.mark.parametrize("text,ok", [(" Blue. ", True), ("RED", False), ("blue or red", False),
                                     ("It is blue", False), ("BLUE!", True), ("", False)])
def test_color_matching(text, ok):
    assert correct(text, "blue") is ok


def test_coverage_is_pixel_weighted():
    assert coverage([1, 3, 0], [0]) == 0.25
    assert coverage([1, 3, 0], [1]) == 0.75


def test_paired_record():
    root = Path(__file__).resolve().parents[1] / "examples"
    data = json.loads((root / "paired.json").read_text(encoding="utf-8"))
    stats = summary(data)
    assert stats == json.loads((root / "paired.summary.json").read_text(encoding="utf-8"))
    assert stats["images"] == 48 and stats["questions"] == 96
    assert len(stats["rows"]) == 6
    assert [s["id"] for s in data["scenes"]] == [s["id"] for s in scenes()]
    for row in stats["rows"][1:]:
        assert row["correct"] == stats["rows"][0]["correct"] - row["lost"] + row["gained"]
        assert 2 * row["both_correct"] <= row["correct"] <= 48 + row["both_correct"]
        if row["method"] == "checker":
            assert row["identical_pairs"] == 48 and row["swap_flips"] == 0
    for s in data["scenes"]:
        for k in SHAPES:
            opts = s["cases"][k]["methods"]
            for key, info in opts.items():
                other = "square" if k == "circle" else "circle"
                if info["keep"] == s["cases"][other]["methods"][key]["keep"]:
                    assert info["swapped"] == info["answer"]
                if key == "local":
                    blocks = Counter((i // 16, i % 8 // 2) for i in info["keep"])
                    assert len(blocks) == 16 and set(blocks.values()) == {2}
    assert "__RUN_DATA__" not in page(data)
