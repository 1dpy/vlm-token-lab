"""Live three-choice path. Read only local learned parameters, never reference answers."""
from functools import lru_cache
import numpy as np
from .correctness import extract
from .retention import suffix
from .r29_fit import score,digest,uncertainty,OUT
from .studio_io import InvalidMedia
from .studio_retention import ReplayRunner,Eager

MODEL_DIGEST="a8d84571cfcfce9562a10d3bbfb5548b94cccb20c1a53410f1eb3f4f8e28346a"


@lru_cache(maxsize=1)
def parameters():
    try:
        with np.load(OUT/"private.npz",allow_pickle=False) as pack:
            if digest(pack)!=MODEL_DIGEST:
                raise InvalidMedia("重评分参数与 R29 归档不一致，请核对本地训练版本。")
            return {k.removeprefix("s_"):pack[k] for k in pack}
    except FileNotFoundError as e:
        raise InvalidMedia("缺少 R29 本地参数。请按 docs/29-replay.md 准备，或切换到 R28 区域保留。") from e


def rescore(runner,v,times,question,choices):
    if choices!="ABC":
        raise InvalidMedia("R29 需要 A、B、C 三个选项。")
    params=parameters()
    stem,*lines=question.splitlines()
    options=[s[3:] for s in lines]
    engine=runner
    if not isinstance(runner,ReplayRunner):
        # Same padding as the measured replay buckets, without recording a graph.
        engine=Eager(runner)
        engine.prompt=runner.prompt
        engine.graphs={("retain5",k):lambda u,p:suffix(engine.net,u,p) for k in (320,352,384,416,448)}
    try:
        f,meta=extract(engine,v,times,stem,options,False)
    except ValueError as e:
        raise InvalidMedia("无法对齐选项，请使用一行英文题干和三行选项。") from e
    logits=score(f,"correct",params)
    detail=dict(base=f["base"].tolist(),gate=round(float(uncertainty(f["base"])[0]),6),
                adjustments=(logits-f["base"]).tolist(),digest=MODEL_DIGEST)
    return meta[-1],choices[int(logits.argmax())],logits.tolist(),detail
