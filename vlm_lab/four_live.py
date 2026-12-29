"""Four-timestamp studio inference. Keep indices local until the model has run."""
import torch

from .evidence import make_plan, Plan
from .media import VideoRunner
from .replay_kernels import language, probe_logits
from .replay_runner import ReplayRunner, pad_right
import numpy as np


def _hidden(runner, ids, frames, depth, size):
    # Keep the same causal right-padding in eager and graph execution. Varying
    # the physical length changes FP16 reductions even on identical tokens.
    if isinstance(runner, ReplayRunner):
        return runner.hidden(ids,frames,depth,size)
    cols = ids==runner.image_id
    x = runner.net.model.text_model.embed_tokens(ids[None])
    x[0,cols] = frames
    h = language(runner.net,pad_right(x,size),depth)
    return h[:,:len(ids)],cols


def select(runner, ids, span, maps):
    """Expose the same selection as the frozen bridge_eval.four control."""
    padded = (isinstance(runner,VideoRunner) and not getattr(runner,"vision_only",False)
              and len(ids)<=416)
    if padded:
        states,cols = _hidden(runner,ids,maps,5,416)
        scores = probe_logits(runner.net,states,cols,span).cpu().numpy()
    else:
        scores = runner.score(ids,span,maps)
    return make_plan(maps,scores,np.ones(256),(4,8,8),budget=176),padded


def padded_choices(runner, short, choices):
    ids = short["input_ids"][0]
    codes = [runner.tok.encode(" "+c,add_special_tokens=False) for c in choices]
    if any(len(x)!=1 for x in codes):
        raise ValueError("Expected single-token option labels")
    states,_ = _hidden(runner,ids,short["image_hidden_states"][0],30,336)
    last = runner.net.model.text_model.norm(states)[:,-1:]
    scores = runner.net.lm_head(last)[0,0,[x[0] for x in codes]].float()
    return choices[int(torch.argmax(scores))],scores.tolist()


def on_timeline(plan, anchors):
    """Move display indices from four model timestamps to eight source timestamps."""
    if len(anchors)!=4 or tuple(sorted(set(anchors)))!=tuple(anchors) or anchors[0]!=0 or anchors[-1]!=7:
        raise ValueError("Invalid keyframes")

    def to_source(index):
        if not 0<=index<256:
            raise ValueError("Invalid four-frame position")
        return 64*anchors[index//64]+index%64

    def expand(x):
        out = np.zeros(512,dtype=x.dtype)
        out.reshape(8,64)[list(anchors)] = x.reshape(4,64)
        return out

    return Plan([to_source(i) for i in plan.kept],
                [tuple(map(to_source,swap)) for swap in plan.swaps],
                [(to_source(i),to_source(j),w) for i,j,w in plan.links],
                expand(plan.response),expand(plan.score))
