from pathlib import Path

import numpy as np
import pytest

from vlm_lab.fusion_geometry import project,read,load,summarize
from vlm_lab.fusion_results import MODES
from vlm_lab.fusion import MODES as TREATMENTS


def test_weight_normalization_and_destination_deduplication():
    r=dict(qid="q1",kept=[0,1],strict=[],expanded=[(2,0,.75),(3,0,.25)])
    result=project(r,np.array([.4,.3,.2,.1]))
    assert result["kept"]==pytest.approx(.7)
    assert result["expanded"]==pytest.approx(dict(reached=.3,incoming=.04375,displaced=.1))
    assert not any(result["strict"].values())


@pytest.mark.parametrize("phase",["dev","hold"])
def test_spatial_archive(phase):
    folder=Path("examples/fusion")/phase
    info=read(folder/"geometry.json")
    assert TREATMENTS==MODES
    assert summarize(info["rows"],load(folder))==info["summary"]
    info["rows"][0]["expanded"]["incoming"]=.9
    with pytest.raises(ValueError):
        summarize(info["rows"],load(folder))
