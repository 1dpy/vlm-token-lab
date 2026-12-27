"""Paired video replay and balanced warm measurements on the experiment 12 inputs."""
from pathlib import Path
import json
import torch

from .benchmark import save
from .media import VideoRunner, frames_for
from .one_probe import choose
from .order_probe import END
from .replay_runner import ReplayRunner
from .temporal import mix
from .temporal_data import ROOT, fingerprint, sources
from .temporal_results import load
from .temporal_study import design, measure, stamp

OUT = Path("runs/refine/video")
ORDER = ("full", "project", "quick")


def execute(r, frames, times, item, features=None):
    torch.cuda.reset_peak_memory_stats()
    start = stamp()
    ids, region = r.prompt(item["question"] + END, times)
    v = r.encode(frames)[0] if features is None else features
    plan = choose(v, r.score(ids, region, v))
    t1 = stamp()
    x, _ = mix(v, plan, "project")
    t2 = stamp()
    pred, logits = r.predict(r.inputs(ids, x, plan.kept), item["choices"])
    t3 = stamp()
    return dict(mode="quick", ms=1000*(t3-start), prepare=1000*(t1-start),
                mix=1000*(t2-t1), answer=1000*(t3-t2), k=len(plan.kept),
                mib=torch.cuda.max_memory_allocated()/2**20, pred=pred, logits=logits), plan


def timing(r, data, old, new):
    results = []
    for i, entry in enumerate(data[:12]):
        item = entry["items"][0]
        frames, times = frames_for(item["video"])

        def trial(mode):
            r.fallbacks.clear()
            build = r.build_ms
            if mode == "quick":
                row = execute(r, frames, times, item)[0]
                ref = new[i]["rows"][0]
            else:
                row = measure(r, frames, times, item["question"], item["choices"], mode)
                ref = old[i]["rows"][0]["modes"][mode]
            row.update(build=r.build_ms-build, fallback=list(r.fallbacks), source=entry["source"])
            if any(row[k] != ref[k] for k in ("pred", "logits")):
                raise ValueError(f"Replay changed: {i}, {mode}")
            return row
        for m in ORDER:
            trial(m)
        for j in range(6):
            offset = (i+j) % 3
            for m in ORDER[offset:] + ORDER[:offset]:
                row = trial(m)
                if row["build"]:
                    raise RuntimeError("Graph built inside measurement")
                results.append(dict(**row, trial=j))
        print("timed", i+1, flush=True)
    save(OUT/"timing.json", results)


@torch.inference_mode()
def main():
    data = sources("fresh")
    meta, old, _ = load(ROOT/"fresh")
    if design("fresh", data) != meta:
        raise RuntimeError("Experiment 12 assets or environment changed")
    meta.update(methods=list(ORDER), budget=176, rounds=6,
                refine={f:fingerprint(Path(__file__).with_name(f)) for f in
                        ("one_probe.py","one_probe_study.py","replay_kernels.py","replay_runner.py")})
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT/"design.json"
    if path.exists() and json.loads(path.read_bytes()) != meta:
        raise RuntimeError("Run signature changed")
    save(path, meta)
    r = ReplayRunner(VideoRunner())
    new = []
    try:
        for i, (entry, ref) in enumerate(zip(data, old, strict=True)):
            path = OUT/f"source-{i:03}.json"
            if entry["source"] != ref["source"]:
                raise ValueError("Source mismatch")
            if not path.exists():
                rows, cache = [], None
                for item, base in zip(entry["items"], ref["rows"], strict=True):
                    if cache != item["video"]:
                        frames, times = frames_for(item["video"])
                        v = r.encode(frames)[0]
                        cache = item["video"]
                    if times != base["times"]:
                        raise ValueError("Times mismatch")
                    r.fallbacks.clear()
                    row, plan = execute(r, frames, times, item, v)
                    rows.append(dict(pred=row["pred"], logits=row["logits"],
                                     correct=row["pred"]==item["label"], kept=plan.kept,
                                     links=plan.links, fallback=list(r.fallbacks)))
                save(path, dict(source=entry["source"], rows=rows))
            new.append(json.loads(path.read_bytes()))
            if new[-1]["source"] != entry["source"]:
                raise ValueError("Bad resume order")
            if i%10 == 9:
                print("source", i+1, "correct", sum(y["correct"] for x in new for y in x["rows"]), flush=True)
        if not (OUT/"timing.json").exists():
            timing(r, data, old, new)
    finally:
        r.close()


if __name__ == "__main__":
    main()
