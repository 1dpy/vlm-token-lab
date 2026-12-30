"""Live selection comparison. No reference answers and no access to study records."""
import torch
from .local_probe import choose
from .replay_kernels import language
from .replay_runner import ReplayRunner
from .retention import probe,positions,resume
from .studio_io import InvalidMedia


class Eager:
    """Use the original full-length prompt when CUDA graph replay is turned off."""
    def __init__(self,runner):
        self.net,self.tok,self.image_id=runner.net,runner.tok,runner.image_id

    def hidden(self,ids,v,depth,size):
        cols=ids==self.image_id
        x=self.net.model.text_model.embed_tokens(ids[None])
        x[0,cols]=v
        return language(self.net,x,depth),cols


def prepare(runner,ids,span,v,question,method):
    engine=runner if isinstance(runner,ReplayRunner) else Eager(runner)
    stem=question.splitlines()[0]
    try:
        x,cols,att,score=probe(engine,ids,span,v,stem)
    except ValueError as exc:
        raise InvalidMedia("题干无法对齐，请用一行完整问题，下一行起填写选项。") from exc
    if method=="retain":
        kept=positions(score,"region")
    elif method=="reuse5":
        kept=choose(v,att).kept
    else:
        raise InvalidMedia("未识别的选区方法。")
    def predict(choices):
        logits=resume(engine,x,cols,kept,choices,eager=isinstance(engine,Eager))
        return choices[max(range(len(choices)),key=logits.__getitem__)],logits
    return kept,predict
