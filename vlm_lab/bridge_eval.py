"""Compare early temporal fusion, nearest reuse, and full eight-frame encoding."""
import numpy as np
import torch

from .bridge import layout, preview, encode_four, restore
from .local_probe import choose
from .temporal import mix
from .order_probe import END
from .replay_runner import ReplayRunner
from .replay_kernels import probe_logits

MODES = ("full", "quick", "four", "uniform", "nearest", "linear", "bridge")


def predict(runner, inputs, visual, choices, full=False):
    ids, region = inputs
    if full:
        kept, values = list(range(512)), visual
    else:
        plan = choose(visual, runner.score(ids, region, visual))
        kept = plan.kept
        values = mix(visual, plan, "project")[0]
    return runner.predict(runner.inputs(ids, values, kept), choices)[1]


def four(runner, text, times, values, choices):
    # Real four-frame alternative, with no interpolated tokens and the same
    # final visual budget. The prompt contains only the four actual timestamps.
    from .evidence import make_plan, apply_plan
    ids, span = runner.prompt(text+END, times)
    # Existing replay buckets only cover eight-frame prompts. Give the shorter
    # control its own right-padded graph, too. Retain eager mode for long text.
    graph = isinstance(runner, ReplayRunner) and not runner.vision_only and len(ids) <= 416
    if graph:
        real, cols = runner.hidden(ids,values,5,416)
        score = probe_logits(runner.net,real,cols,span).cpu().numpy()
    else:
        score = runner.score(ids, span, values)
    plan = make_plan(values, score, np.ones(256), (4,8,8), budget=176)
    out = runner.inputs(ids,apply_plan(values,plan),plan.kept)
    short = out["input_ids"][0]
    if not graph or len(short)>336:
        return runner.predict(out, choices)[1]
    codes = [runner.tok.encode(" "+c, add_special_tokens=False) for c in choices]
    if not all(len(c)==1 for c in codes):
        raise ValueError("Expected single-token labels")
    h, _ = runner.hidden(short,out["image_hidden_states"][0],30,336)
    last = runner.net.model.text_model.norm(h)[:,-1:]
    return runner.net.lm_head(last)[0,0,[c[0] for c in codes]].float().tolist()


def evaluate(runner, frames, times, text, choices):
    import torch.nn.functional as F
    x = preview(frames)
    spec = layout(x, times)
    fixed = layout(x, times, uniform=True)
    v = runner.encode(frames)[0]
    anchors = encode_four(runner, frames, spec)
    ids = runner.prompt(text+END, times)
    scores = dict(full=predict(runner, ids, v, choices, True),
                  quick=predict(runner, ids, v, choices),
                  four=four(runner, text, [times[i] for i in spec.anchors], anchors, choices))
    errors = {}
    for mode in ("uniform","nearest","linear","bridge"):
        s = fixed if mode == "uniform" else spec if mode == "bridge" else layout(x,times,blend=mode)
        a = encode_four(runner,frames,s) if mode == "uniform" and s.anchors != spec.anchors else anchors
        estimated = restore(a, s)
        original = v.float().reshape(8,64,-1)
        error = 1.-F.cosine_similarity(original, estimated.float().reshape_as(original), dim=2)
        mask = [i for i in range(8) if i not in s.anchors]
        errors[mode] = round(float(error[mask].mean()), 7)
        scores[mode] = predict(runner, ids, estimated, choices)
    return dict(anchors=list(spec.anchors), scores=scores, error=errors)


def dev():
    from .temporal_data import sources
    from .media import VideoRunner, frames_for
    from .replay_runner import ReplayRunner
    from .bridge_data import OUT
    import json
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True,parents=True)
    engine = ReplayRunner(VideoRunner())
    out = []
    try:
        with torch.inference_mode():
            for src in sources("dev")+sources("fresh")[:36]:
                item = src["items"][0]
                row = evaluate(engine,*frames_for(item["video"]),item["question"],item["choices"])
                row.update(source=src["source"],answer=item["choices"].index(item["label"]))
                out.append(row)
                if len(out)%8==0:
                    print(len(out), {m:sum(np.argmax(r["scores"][m])==r["answer"] for r in out).item()
                                     for m in MODES},flush=True)
            (OUT/"dev.json").write_text(json.dumps(out),encoding="utf8")
            print({m:round(float(np.mean([r["error"][m] for r in out])),6) for m in out[0]["error"]})
    finally:
        engine.close()


if __name__=="__main__":
    dev()
