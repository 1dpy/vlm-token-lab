"""Optional three-choice horizontal displacement demo. Depends only on local weights."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from .balanced_motion import classify
from .r31_cache import endpoint
from .r31_fit import digest
from .studio_io import InvalidMedia
from .studio_retention import prepare

LOCK='aef6b53dc9b1f4821eb303b8755288b0ca1eec312e321fc07df7789bd159a3f8'


@lru_cache(maxsize=1)
def parameters():
    try:
        with np.load(Path('runs/r31/motion.npz'),allow_pickle=False) as saved:
            params=dict(saved)
    except FileNotFoundError as e:
        raise InvalidMedia('请按 docs/31-replay.md 准备本机方向参数。') from e
    if digest(params)!=LOCK:
        raise InvalidMedia('方向参数与 R31 不符，请核对参数文件。')
    return params


def motion(runner,ids,region,v,question,choices,frames):
    kept,predict=prepare(runner,ids,region,v,question,'retain')
    _,base=predict(choices)
    stem,*opts=question.splitlines()
    a,mask=endpoint(v,kept)
    try:
        scores,points,_=classify(a,mask,frames[0].size[::-1],stem,[o[3:] for o in opts],base,parameters())
    except ValueError as e:
        raise InvalidMedia('请明确一个人物或物品，并分别给出向左、向右、水平基本不变三个英文选项。') from e
    detail=dict(start=float(points[0,0]),end=float(points[1,0]),delta=float(points[1,0]-points[0,0]),
                base=list(map(float,base)),digest=LOCK)
    return kept,choices[int(scores.argmax())],scores.tolist(),detail
