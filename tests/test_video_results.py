from pathlib import Path
from copy import deepcopy

import numpy as np
import pytest

from vlm_lab.results import load
from vlm_lab.video_geometry import frame_coverage, summarize as geometry
from vlm_lab.video_results import check_scores, paired, read, summarize, verify, centered
from vlm_lab.video_recheck import exact_swap, stability


def test_frame_area():
    assert np.array_equal(frame_coverage(100,100), np.ones(64))
    a = frame_coverage(160,90).reshape(8,8)
    assert np.all(a[0]==0) and np.all(a[-1]==0)
    assert a.mean()==.5625
    assert np.array_equal(a.T, frame_coverage(90,160).reshape(8,8))


def test_source_resampling_is_not_an_independent_question_bootstrap():
    stats = paired([1,0,0,1], [0,1,1,0], np.array([[0,0],[0,1],[1,1]]))
    assert stats == dict(gain=2,loss=2,pp=0.,low=0.,high=0.)
    z = centered({"logits":[12.,13.,14.], "back":[1.,2.,3.]})
    assert np.all(z==0)


def test_sparse_outcome_permutation_and_timing_repeat():
    assert exact_swap([0,0]) == 1
    assert exact_swap([1,-1,0]) == 1
    assert exact_swap([1,1,1,1] + [0]*68) == .125
    assert exact_swap([2,-1,1]) == .75
    folder = Path("examples/video-recheck")
    args = read(Path("examples/video-test"))
    second = load(folder/"timing.json")
    assert stability(*args,second) == load(folder/"summary.json")
    with pytest.raises(ValueError, match="schedule"):
        stability(*args, second[::-1])


def test_dev_replay_and_no_label_leakage():
    root = Path("examples/video-dev")
    design,pairs,repeat = read(root)
    old = load(Path("examples/paired-media/records.json"))
    assert summarize(design,pairs,repeat) == load(root/"summary.json")
    for i, pair in enumerate(pairs):
        for j,row in enumerate(pair["rows"]):
            reference = old[2*i+j]
            assert reference["source"] == pair["source"]
            for name in ("full","frame","single","pair","merge","joint"):
                for key in ("logits","pred","swaps","links","correct"):
                    assert row["modes"][name][key] == reference["results"][name][key]
                if name != "full":
                    assert row["modes"][name]["kept"] == reference["results"][name]["kept"]
            assert "labels" not in pair and "question" not in pair and "truth" not in row


@pytest.mark.parametrize("split", ["dev","test"])
def test_saved_video_audit(split):
    root = Path("examples/video-"+split)
    design,pairs,repeat = read(root)
    report = summarize(design,pairs,repeat)
    assert report == load(root/"summary.json")
    spatial = load(root/"geometry.json")
    assert geometry(pairs, spatial["sizes"]) == spatial["methods"]
    if split=="test":
        other = load(Path("examples/video-dev/design.json"))
        assert set(other["sources"]).isdisjoint(design["sources"])
        for key in ("files","manifest","modes","speed","grid","policy"):
            assert other[key] == design[key]


def test_corruption_detection():
    design,pairs,repeat = read(Path("examples/video-dev"))
    with pytest.raises(ValueError, match="Missing or duplicate"):
        verify(design,pairs[:-1],repeat)
    with pytest.raises(ValueError,match="timing sample"):
        verify(design,pairs,repeat[:-1])
    row = pairs[0]["rows"][0]
    for action, message in [
        (lambda r:r["modes"]["dual"]["kept"].pop(), "retention"),
        (lambda r:r["modes"]["dual"]["links"].append([0,0,1]),"merge"),
        (lambda r:r["modes"]["full"].update(pred="X"),"Prediction"),
        (lambda r:r.update(k=r["k"]+1),"budget"),
    ]:
        bad = deepcopy(row)
        action(bad)
        with pytest.raises(ValueError, match=message):
            check_scores(bad)
