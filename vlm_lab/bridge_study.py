"""R23: freeze the solver, run new clips once, independently time complete calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
import torch

from .bridge_data import DATA, MOMENTS, MOMENTS_HASH, OUT, TASKS, HASHES, items
from .bridge_eval import evaluate, predict, four
from .bridge import encode, encode_four, preview, layout
from .media import VideoRunner
from .order_probe import END
from .replay_runner import ReplayRunner
from .temporal_data import fingerprint

TIMED = ("full","quick","four","bridge")
REPEATS = 4
PER_GROUP = 8


def clip(task, row):
    if task == TASKS[0]:
        with ZipFile(MOMENTS) as archive:
            return archive.read("Moments_in_Time_Raw/videos/"+row["video"])
    return (DATA/task/row["video"]).read_bytes()


def unpack(blob, start=0., end=None):
    """Decode only the input window. Never consult the annotated target event."""
    import av
    with av.open(BytesIO(blob)) as movie:
        stream = movie.streams.video[0]
        stream.thread_count = 2
        if start:
            movie.seek(int(start/stream.time_base), stream=stream, backward=True)
        frames = []
        for f in movie.decode(stream):
            if f.time is None or f.time < start-1e-6:
                continue
            if end is not None and f.time >= end:
                break
            frames.append(f)
        t = np.asarray([f.time for f in frames], dtype=float)
        if len(t) < 2 or np.any(np.diff(t) <= 0):
            raise ValueError("Insufficient ordered frames")
        points = np.linspace(start if end else t[0], end if end else t[-1], 8)
        pick = np.abs(points[:,None]-t).argmin(axis=1)
        if len(set(pick)) != 8:
            pick = np.linspace(0,len(t)-1,8).round().astype(int)
        return [frames[i].to_image() for i in pick], (t[pick]-(start if end else t[0])).tolist()


def inputs(blob,r):
    labels = "ABCD"[:len(r["candidates"])]
    text = r["question"]+"\n"+"\n".join(f"{c}. {s}" for c,s in zip(labels,r["candidates"]))
    return (*unpack(blob,r.get("start",0.),r.get("end")),text,labels)


def old_hashes():
    previous = set(json.loads(Path("examples/sealed/overlap.json").read_bytes())["tempcompass"])
    for name in ("sealed/video","sealed/count","directions/rows"):
        for line in Path(f"examples/{name}.jsonl").read_bytes().splitlines():
            previous.add(json.loads(line)["sha"])
    from .get_moments import ROOT
    with ZipFile(ROOT/"sta.zip") as z:
        for r in json.loads((ROOT/"action_localization.json").read_bytes()):
            previous.add(sha256(z.read("sta/sta_video/"+r["video"])).hexdigest())
    return previous


def manifest():
    import transformers
    from .video_study import verify_assets
    if sha256(MOMENTS.read_bytes()).hexdigest() != MOMENTS_HASH:
        raise ValueError("Corrupt Moments clips")
    old = old_hashes()
    seen = set()
    data = []
    for t in TASKS:
        for idx,r in items(t):
            sha = sha256(clip(t,r)).hexdigest()
            if sha in old or sha in seen:
                raise ValueError(("Duplicate video",t,idx))
            seen.add(sha)
            data.append((t,idx,r,sha))
    files = ("bridge","bridge_eval","bridge_data","bridge_study","media","local_probe",
             "temporal","order_probe","replay_runner","replay_kernels","evidence")
    config = dict(torch=str(torch.__version__),transformers=transformers.__version__,
                  gpu=torch.cuda.get_device_name(),metadata=HASHES,model=verify_assets(),
                  code={f:fingerprint(Path(__file__).with_name(f+".py")) for f in files},
                  prior=sorted(old),sources=[(t,idx,sha) for t,idx,_,sha in data])
    return data, config


def write(path,value):
    blob = json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n"
    if path.exists():
        if path.read_text("utf8") != blob:
            raise ValueError(f"Stale record {path}")
        return
    tmp = path.with_suffix(".partial")
    tmp.write_text(blob, encoding="utf8")
    tmp.replace(path)


def single(engine, frames, times, text, choices, mode):
    if mode == "four":
        spec = layout(preview(frames),times)
        values = encode_four(engine,frames,spec)
        return four(engine,text,[times[i] for i in spec.anchors],values,choices)
    ids = engine.prompt(text+END,times)
    values = (encode(engine,frames,times)[0] if mode=="bridge" else engine.encode(frames)[0])
    return predict(engine,ids,values,choices,full=mode=="full")


def benchmark(engine, args, targets, offset):
    # No memoization of pixels, encoded maps, plans or answers. Each method warms up.
    for mode in TIMED:
        if single(engine,*args,mode) != targets[mode]:
            raise ValueError("Answer replay mismatch: "+mode)
    rounds = []
    for i in range(REPEATS):
        shift = (offset+i)%len(TIMED)
        row = []
        for mode in TIMED[shift:]+TIMED[:shift]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = single(engine,*args,mode)
            torch.cuda.synchronize()
            ms = (time.perf_counter()-start)*1000
            if result != targets[mode]:
                raise ValueError("Inconsistent scores: "+mode)
            row.append([mode, round(ms,3)])
        rounds.append(row)
    return rounds


def key(task,idx):
    return sha256(f"bridge-23/{task}/{idx}".encode()).digest()


def selected(data):
    return [(t,i) for t in TASKS for i in sorted([k for g,k,_,_ in data if g==t],
                                                key=lambda j:key(t,j))[:PER_GROUP]]


def prepared(data,folder):
    """Prefetch one clip on CPU, with bounded memory and ordered failures."""
    def prepare(item):
        t,i,r,sha = item
        blob = clip(t,r)
        if sha256(blob).hexdigest()!=sha:
            raise ValueError("Changed source")
        return inputs(blob,r)
    pending = None
    with ThreadPoolExecutor(1) as pool:
        for n,(task,i,r,sha) in enumerate(data,1):
            dest = folder/f"{task}-{i}.json"
            if dest.is_file():
                saved = json.loads(dest.read_bytes())
                if (saved["task"],saved["idx"],saved["sha"]) != (task,i,sha):
                    raise ValueError("Stale results")
                continue
            queued = pool.submit(prepare, (task,i,r,sha))
            if pending is not None:
                yield pending
            pending = (n,task,i,r,sha,dest,queued)
        if pending is not None:
            yield pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data, config = manifest()
    print("Validated",len(data),"videos. Previous unique bytes:",len(config["prior"]),flush=True)
    if args.check:
        return
    folder = OUT/"test"
    folder.mkdir(exist_ok=True, parents=True)
    write(folder/"design.json",config)
    trial = selected(data)
    engine = ReplayRunner(VideoRunner())
    try:
        with torch.inference_mode():
            for n,task,i,r,sha,dest,future in prepared(data,folder):
                call = future.result()
                row = evaluate(engine,*call)
                row.update(task=task,idx=i,sha=sha,answer=r["candidates"].index(r["answer"]),
                           times=call[1])
                write(dest,row)
                if n%10==0 or n==len(data):
                    print(n,"/",len(data),task,flush=True)
            print("timing",len(trial),flush=True)
            for j,(task,i) in enumerate(trial):
                dest = folder/f"speed-{j}.json"
                if dest.exists():
                    continue
                r = next(r for t,k,r,_ in data if task==t and i==k)
                expected = json.loads((folder/f"{task}-{i}.json").read_bytes())
                call = inputs(clip(task,r),r)
                engine.fallbacks.clear()
                times = benchmark(engine,call,expected["scores"],j)
                write(dest,dict(task=task,idx=i,rounds=times,fallbacks=engine.fallbacks))
                print("timed",j+1,flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
