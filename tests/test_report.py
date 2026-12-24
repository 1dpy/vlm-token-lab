"""Check the saved example without loading model weights."""
import json
from pathlib import Path
import pytest

from vlm_lab.report import page


@pytest.mark.parametrize("name", ["probe.json", "layer10.json"])
def test_saved_run(name):
    report = Path(__file__).resolve().parents[1] / "examples" / name
    run = json.loads(report.read_text(encoding="utf-8"))
    a, b = run["cases"]
    for case in [a, b]:
        ids = case["kept_indices"]
        assert len(ids) == run["keep_count"]
        assert sorted(set(ids)) == ids and 0 <= ids[0] <= ids[-1] < 64
        assert case["answers"]["replay_full"] == case["answers"]["original"]
        assert 0 <= case["merged_count"] <= 64 - len(ids)
        assert 0 <= case["attention_mass_kept"] <= 1
    assert len(set(a["kept_indices"]) & set(b["kept_indices"])) == run["shared_count"]
    assert run["shared_count_by_layer"][run["layer_zero_based"]] == run["shared_count"]
    a["answers"]["merged"] = "<untrusted>"
    html = page(run)
    assert "<untrusted>" not in html and "&lt;untrusted&gt;" in html
    assert html.count("<section ") == 4 and html.count("<article>") == 8
    assert "@panels" not in html
