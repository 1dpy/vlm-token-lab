"""Prospective R24 comparison. Never pass an answer, source ID or task to a model."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import time

import av
import numpy as np
import torch

from .bridge import preview, layout, encode_four
from .bridge_eval import four, predict
from .bridge_study import write, unpack
from .download import checksum
from .evidence import apply_plan
from .four_live import select, padded_choices
from .get_siglip import SPEC, MODEL
from .media import VideoRunner
from .order_probe import END
from .replay_runner import ReplayRunner
from .semantic import observe, compare
from .semantic_data import METADATA, OUT, rows
from .semantic_encoder import Encoder
from .temporal_data import fingerprint

FOLDER = OUT/"test"
FILES = ("semantic","semantic_data","semantic_encoder","semantic_study","four_live","bridge",
         "bridge_study","bridge_eval","order_probe","media","evidence","replay_runner","replay_kernels")


def decode(blob,row):
    if "end" in row:
        return unpack(blob,row.get("start",0.),row["end"])
    # Full clips may decode to several GiB. Retain only the nearest frames to
    # eight uniform targets on the stream clock, with exact first/last images.
    with av.open(BytesIO(blob)) as c:
        v = c.streams.video[0]
        v.thread_count = 2
        if not v.duration or not v.average_rate:
            raise ValueError("Missing clock")
        span = max(0.,float(v.duration*v.time_base-1/v.average_rate))
        pool = [None]*8
        delta = np.full(8,np.inf)
        for f in c.decode(v):
            if f.time is None:
                continue
            if pool[0] is None:
                grid = f.time+np.linspace(0,span,8)
            error = np.abs(grid-f.time)
            for i in np.flatnonzero(error<delta):
                delta[i],pool[i] = error[i],f
            pool[-1] = f
        if any(f is None for f in pool):
            raise ValueError("No frames")
        times = [f.time-pool[0].time for f in pool]
        if np.any(np.diff(times)<0):
            raise ValueError("Unordered frames")
        return [f.to_image() for f in pool],times


def prompt(stem,opts):
    return stem+"\n"+"\n".join(f"{c}. {o}" for c,o in zip("ABCD",opts,strict=True))


def scores(runner,verifier,frames,times,stem,opts):
    text = prompt(stem,opts)
    full = predict(runner,runner.prompt(text+END,times),runner.encode(frames)[0],"ABCD",True)
    spec = layout(preview(frames),times)
    a = list(spec.anchors)
    values = encode_four(runner,frames,spec)
    t4 = [times[i] for i in a]
    ids,span = runner.prompt(text+END,t4)
    chosen,padded = select(runner,ids,span,values)
    def read(v):
        short = runner.inputs(ids,v,chosen.kept)
        if padded and short["input_ids"].shape[1]<=336:
            return padded_choices(runner,short,"ABCD")[1]
        return runner.predict(short,"ABCD")[1]
    base = read(apply_plan(values,chosen))
    drop = read(values[chosen.kept])
    # Reverse display order; map scores back to the original answer identities.
    flipped = four(runner,prompt(stem,opts[::-1]),t4,values,"ABCD")[::-1]
    ev = observe(verifier,verifier.images(frames),stem,opts)
    methods,detail = compare(ev,times,a,base)
    methods.update(full=full, four=base, drop=drop, flip=flipped,
                   fused_flip=compare(ev,times,a,flipped)[0]["fused"],
                   fused_drop=compare(ev,times,a,drop)[0]["fused"])
    return dict(scores=methods,anchors=a,times=times,evidence=ev,links=len(chosen.links),
                kept=len(chosen.kept),cut=detail["cut"])


def policy():
    import transformers
    from .video_study import verify_assets
    for name,d in SPEC["files"].items():
        if checksum(MODEL/name)!=d:
            raise ValueError(name)
    return dict(metadata=METADATA, model=verify_assets(), verifier=SPEC, av=av.__version__,
                torch=str(torch.__version__), transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(),
                code={f:fingerprint(Path(__file__).with_name(f+".py")) for f in FILES},
                protocol=fingerprint(Path("docs/24-protocol.md")))


def prior():
    config = json.loads(Path("examples/bridge/design.json").read_bytes())
    return set(config["prior"]) | {r[2] for r in config["sources"]}


def prepare(item):
    task,i,key,path,row = item
    blob = path.read_bytes()
    return sha256(blob).hexdigest(),decode(blob,row)


def queue(data):
    with ThreadPoolExecutor(1) as pool:
        pending = None
        for n,item in enumerate(data,1):
            task,i,key,path,row = item
            dest = FOLDER/f"{task}-{i}.json"
            if dest.exists():
                saved = json.loads(dest.read_bytes())
                if saved["sha"]!=checksum(path) or saved["group"]!=key:
                    raise ValueError("Source changed")
                yield n,item,dest,None
                continue
            future = pool.submit(prepare,item)
            if pending is not None:
                yield pending
            pending = n,item,dest,future
        if pending is not None:
            yield pending


def timed(runner,verifier,clips):
    from .studio_engine import run_video
    runner.original.semantic_encoder = verifier
    for j,item in enumerate(clips):
        task,i,key,path,row = item
        dest = FOLDER/f"speed-{j}.json"
        if dest.exists():
            continue
        saved = json.loads((FOLDER/f"{task}-{i}.json").read_bytes())
        h,(frames,times) = prepare(item)
        if h!=saved["sha"]:
            raise ValueError("Source changed")
        text = prompt(row["question"],row["candidates"])
        order = ["four","semantic"]
        results = []
        for k in range(5):
            pair = {}
            for name in order[::1 if (k+j)%2 else -1]:
                torch.cuda.synchronize()
                start = time.perf_counter()
                out = run_video(runner,frames,times,text,"ABCD",name+"_only",{})
                torch.cuda.synchronize()
                elapsed = (time.perf_counter()-start)*1000
                target = saved["scores"]["fused" if name=="semantic" else name]
                if not np.allclose(out["scores"][1],target,rtol=0.,atol=1.e-7):
                    raise ValueError((task,i,name,"Live and study scores differ"))
                pair[name] = round(elapsed,3)
            if k:
                results.append(pair)
        write(dest,dict(task=task,idx=i,rounds=results))
        print("timed",j+1,flush=True)


def main():
    torch.set_num_threads(4)
    FOLDER.mkdir(exist_ok=True,parents=True)
    data = list(rows())
    write(FOLDER/"policy.json",policy())
    seen = prior()
    print("prior hashes",len(seen),flush=True)
    runner = ReplayRunner(VideoRunner())
    try:
        verifier = Encoder()
        trial = []
        with torch.inference_mode():
            for n,item,dest,future in queue(data):
                task,i,key,path,row = item
                if sum(t[0]==task for t in trial)<4:
                    trial.append(item)
                if future is None:
                    h = json.loads(dest.read_bytes())["sha"]
                else:
                    h,call = future.result()
                if h in seen:
                    raise ValueError(("duplicate video",task,i))
                seen.add(h)
                if future is None:
                    continue
                candidate = row["candidates"]
                result = scores(runner,verifier,*call,row["question"],candidate)
                result.update(task=task,idx=i,sha=h,group=key,answer=candidate.index(row["answer"]))
                write(dest,result)
                if n%10==0 or n==len(data):
                    print(n,"/",len(data),task,flush=True)
            timed(runner,verifier,trial)
    finally:
        runner.close()


if __name__=="__main__":
    main()
