"""Check accelerated planning and add a four-probe budget-matched control."""
import json
from pathlib import Path
import torch

from .benchmark import save
from .evidence import make_plan
from .local_probe import choose
from .media import VideoRunner, frames_for
from .one_probe import choose as reference
from .one_probe_study import OUT as INITIAL
from .order_probe import END
from .replay_runner import ReplayRunner
from .temporal import mix
from .temporal_data import ROOT, fingerprint, sources
from .temporal_results import load
from .temporal_study import design, measure, stamp

OUT = Path("runs/refine/local")
ORDER = ("full", "project", "quick", "local")


def compute(r, frames, times, item, mode):
    if mode in ("full", "project"):
        return measure(r, frames, times, item["question"], item["choices"], mode)
    torch.cuda.reset_peak_memory_stats()
    t = stamp()
    ids, region = r.prompt(item["question"]+END, times)
    v = r.encode(frames)[0]
    att = r.score(ids, region, v)
    pick = choose(v, att) if mode=="local" else reference(v, att)
    t1 = stamp()
    x, _ = mix(v, pick, "project")
    t2 = stamp()
    pred, logits = r.predict(r.inputs(ids, x, pick.kept), item["choices"])
    t3 = stamp()
    return dict(mode=mode, ms=1000*(t3-t), prepare=1000*(t1-t), mix=1000*(t2-t1),
                answer=1000*(t3-t2), mib=torch.cuda.max_memory_allocated()/2**20,
                k=len(pick.kept), pred=pred, logits=logits)


def timing(r, data, old, quick):
    results = []
    for i, src in enumerate(data[:12]):
        item = src["items"][0]
        frames, times = frames_for(item["video"])
        def trial(m):
            r.fallbacks.clear()
            before = r.build_ms
            row = compute(r, frames, times, item, m)
            ref = (old[i]["rows"][0]["modes"][m] if m in ("full","project")
                   else quick[i]["rows"][0])
            if any(row[k]!=ref[k] for k in ("logits","pred")):
                raise ValueError("Warm replay mismatch")
            return dict(**row, build=r.build_ms-before, source=src["source"], fallback=list(r.fallbacks))
        for m in ORDER:
            trial(m)
        # Cyclic order and its reversal balance both position and neighbours.
        for j in range(8):
            order = ORDER if j < 4 else ORDER[::-1]
            k = (i+j)%4
            for m in order[k:]+order[:k]:
                row = trial(m)
                if row["build"]:
                    raise RuntimeError("Unexpected graph capture")
                results.append(dict(**row, trial=j))
        print("timed", i+1, flush=True)
    save(OUT/"timing.json", results)


def verify(r, v, times, item, ref):
    ids, region = r.prompt(item["question"]+END, times)
    neutral, ctrl = r.prompt("Describe this video.", times)
    att = r.score(ids, region, v)
    plan, slow = choose(v, att), reference(v, att)
    for k in ("kept", "links", "swaps"):
        if getattr(plan,k) != getattr(slow,k):
            raise ValueError("Sparse geometry changed "+k)
    if plan.kept != ref["kept"] or json.loads(json.dumps(plan.links)) != ref["links"]:
        raise ValueError("Initial results no longer match")
    def predict(pick):
        x, _ = mix(v, pick, "project")
        return r.predict(r.inputs(ids, x, pick.kept), item["choices"])
    pred, logits = predict(plan)
    if (pred,logits) != (ref["pred"],ref["logits"]):
        raise ValueError("Prediction mismatch")
    rev = v.reshape(8,64,-1).flip(0).reshape_as(v)
    four = make_plan(v, att, r.score(neutral,ctrl,v), (8,8,8), budget=176,
                     reverse=(r.score(ids,region,rev), r.score(neutral,ctrl,rev)))
    p, scores = predict(four)
    return dict(pred=pred, logits=logits, verified=True, correct=pred==item["label"],
                fixed=dict(pred=p, logits=scores, correct=p==item["label"], k=len(four.kept)))


@torch.inference_mode()
def main():
    data = sources("fresh")
    meta, old, _ = load(ROOT/"fresh")
    _, quick, _ = load(INITIAL)
    if meta != design("fresh", data):
        raise ValueError("Environment mismatch")
    OUT.mkdir(exist_ok=True, parents=True)
    meta.update(refine={f:fingerprint(Path(__file__).with_name(f)) for f in
                        ("local_probe.py","local_study.py","one_probe.py","replay_runner.py","replay_kernels.py")},
                methods=list(ORDER), budget=176, rounds=8)
    path = OUT/"design.json"
    if path.exists() and json.loads(path.read_bytes()) != meta:
        raise ValueError("Run signature mismatch")
    save(path,meta)
    r = ReplayRunner(VideoRunner())
    try:
        for i,(src,a,b) in enumerate(zip(data,old,quick,strict=True)):
            path = OUT/f"source-{i:03}.json"
            if src["source"] != a["source"] or src["source"] != b["source"]:
                raise ValueError("Source mismatch")
            if path.exists():
                if json.loads(path.read_bytes())["source"] != src["source"]:
                    raise ValueError("Invalid resume point")
                continue
            frames,times = frames_for(src["items"][0]["video"])
            v = r.encode(frames)[0]
            rows = []
            for item,ref,arch in zip(src["items"], b["rows"], a["rows"], strict=True):
                if item["video"] != src["source"] or times != arch["times"]:
                    raise ValueError("Video changed")
                rows.append(verify(r, v, times, item, ref))
            save(path, dict(source=src["source"], rows=rows))
            if i%10==9:
                print("verified",i+1,flush=True)
        if not (OUT/"timing.json").exists():
            timing(r, data, old, quick)
    finally:
        r.close()


if __name__=="__main__":
    main()
