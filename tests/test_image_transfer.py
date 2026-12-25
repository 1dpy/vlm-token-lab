from pathlib import Path
import numpy as np
import pytest
import torch

from vlm_lab.image_transfer import ImageGuide, VARIANTS, summarize
from vlm_lab.results import load


def test_three_pairs_of_masks_on_image_grid():
    rng = np.random.default_rng(2027)
    neutral = np.ones(576)
    question = torch.from_numpy(rng.random(576))
    visual = torch.from_numpy(rng.random((576, 12))).float()
    plans = {s:ImageGuide(neutral,s).select(visual, question, 172) for s in VARIANTS}
    assert plans["single"].kept == plans["merge"].kept
    assert plans["pair"].kept == plans["joint"].kept
    assert plans["joint"].links and plans["joint"].swaps
    assert plans["single"].links == plans["pair"].links == []
    assert all(len(x.kept)==172 for x in plans.values())
    with pytest.raises(ValueError):
        ImageGuide(neutral, "swap").select(visual, question, 172)


def test_llava_transfer_development_only():
    folder = Path("examples/image-transfer")
    design = load(Path("examples/gqa/design.json"))
    dev = [x for x in design["sample"] if x["split"]=="dev"]
    records = load(folder/"records.json")
    assert len(dev)==len(records)==24
    assert summarize(records) == load(folder/"summary.json")
    assert load(folder/"design.json")["policy"] == design["config"]
    for i,(expected,pair) in enumerate(zip(dev,records,strict=True)):
        assert expected["image"] == pair["image"]
        assert expected["qids"] == [r["qid"] for r in pair["rows"]]
        for j,row in enumerate(pair["rows"]):
            assert row["k"] == design["dev_counts"][i*2+j]
            modes, gap, score = row["modes"], row["response"], np.asarray(row["score"])
            assert len(score)==len(gap)==576 and np.isclose(score.sum(),1)
            assert set(modes) == {"adaptive","fusion",*VARIANTS}
            for mode, r in modes.items():
                assert len(r["kept"]) == row["k"] and r["kept"]==sorted(set(r["kept"]))
                assert min(r["kept"]) >= 0 and max(r["kept"]) < 576
                if mode not in VARIANTS:
                    continue
                slots = set(r["kept"])
                assert r["fused"]==len(r["links"])==len({x[0] for x in r["links"]})
                assert score[r["kept"]].sum() >= .99*score[modes["single"]["kept"]].sum()-1e-9
                for a,b,c in r["swaps"]:
                    assert {a,b} <= slots and c not in slots and abs(gap[a]-gap[b])>=.85
                    assert max(abs(a//24-b//24),abs(a%24-b%24)) == 1
                for x,y,sim in r["links"]:
                    assert x not in slots and y in slots and abs(gap[x]-gap[y])<=.3 and sim>=.60
                    assert max(abs(x//24-y//24),abs(x%24-y%24)) == 1
            for a,b in (("adaptive","fusion"),("single","merge"),("pair","joint")):
                assert modes[a]["kept"]==modes[b]["kept"]
