import copy
import numpy as np
import pytest
import torch
from vlm_lab import local_probe, one_probe
from vlm_lab.refine_results import compare, timing
from vlm_lab.refine_report import build


def test_offline_report(tmp_path):
    file = tmp_path/"report.html"
    build(file)
    page = file.read_text(encoding="utf8")
    assert "/*RECORDS*/null" not in page
    assert "00665893" in page and "08161484" in page
    assert "147.73355" in page
    assert "https://" not in page


@pytest.mark.parametrize("seed",[0,1,2,3,4])
def test_sparse_scan_exact(seed):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn((512,16),generator=g)
    att = np.random.default_rng(seed).exponential(size=512)
    if seed == 0:
        v.fill_(1)
        att.fill(1)
    elif seed <= 2:
        v[:,0] = 6
    elif seed == 3:
        v.zero_()
    expected = one_probe.choose(v,att)
    got = local_probe.choose(v,att)
    for key in ("kept","links","swaps"):
        assert getattr(got,key)==getattr(expected,key)
    assert len(got.kept)==176
    assert {j//64 for j in got.kept}==set(range(8))
    if seed in (1,2):
        assert got.links and got.swaps


def test_grid_and_paired_summary():
    grid = local_probe.adjacency()
    assert grid.shape==(512,26)
    assert (grid[0]<512).sum()==7 and (grid[73]<512).sum()==26
    assert not (grid==np.arange(512)[:,None]).any()
    def row(a,b):
        return {"a":{"correct":a},"b":{"correct":b}}
    report = compare([[row(True,False)],[row(True,True),row(False,True)]],"a","b")
    assert report["gain"]==report["loss"]==1 and report["pp"]==0
    assert report["ci"]==[-50,100]


def test_reject_incomplete_and_duplicate_timing():
    modes=["full","fusion"]
    cases={"a":{m:{"ids":[1]} for m in modes}}
    rows=[dict(qid="a",mode=m,trial=0,ttft=2,mib=3,ids=[1]) for m in modes]
    assert timing(rows,cases,modes,1,False)["fusion"]["full"]["ratio"]==1
    for bad in [rows[:1],rows+rows,rows+[copy.deepcopy(rows[0])]]:
        with pytest.raises(ValueError):
            timing(bad,cases,modes,1,False)
    rows[0]["ids"]=[2]
    with pytest.raises(ValueError):
        timing(rows,cases,modes,1,False)
