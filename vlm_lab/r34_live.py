"""Serving policy for the verified, single-request R34 execution path."""
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import json


@lru_cache(maxsize=1)
def compatible():
    import torch
    root=Path('examples/latency')
    if not torch.cuda.is_available() or not (root/'summary.json').exists():
        return False
    plan=json.loads((root/'plan.json').read_bytes())
    return (json.loads((root/'summary.json').read_bytes())['adopt']
            and plan['torch']==str(torch.__version__) and plan['gpu']==torch.cuda.get_device_name()
            and plan['transformers']==version('transformers') and plan['bnb']==version('bitsandbytes'))


def predict(engine,frame,question,compare,requested):
    import torch
    from .r33_base import encode,full
    from .selective_evidence import forward
    from .qwen_replay import QwenReplay
    model=engine.runner
    fast=requested and compatible()
    timing={}
    result={}
    with torch.inference_mode():
        if fast:
            if engine.image_replay is None:
                engine.image_replay=QwenReplay(model)
            runner=engine.image_replay
            for k in (['selective','full'] if compare else ['selective']):
                before=runner.fallbacks
                builds=len(runner.build_ms)
                torch.cuda.synchronize()
                start=perf_counter()
                result[k]=runner.run(frame,question,k=='selective')
                torch.cuda.synchronize()
                timing[k]=dict(ms=1000*(perf_counter()-start),built=len(runner.build_ms)>builds,
                               fallback=runner.fallbacks!=before)
            if compare:
                result.update(forward(model,encode(model,frame),question,('drop',)))
        else:
            visual=encode(model,frame)
            result=forward(model,visual,question,('drop','selective') if compare else ('selective',))
            if compare:
                result['full']=dict(z=full(model,visual,question))
    return dict(methods=result,timing=timing,replay=fast)
