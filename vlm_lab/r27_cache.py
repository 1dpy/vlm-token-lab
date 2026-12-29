"""Encode historical training and development sources, with frozen weights."""
from hashlib import sha256
import numpy as np
import torch
from .r27_data import OUT,old,TASKS
from .bridge_study import clip,unpack
from .media import VideoRunner
from .replay_runner import ReplayRunner
from .order_probe import END
from .semantic_study import decode


def prepare(entry):
    phase,task,i,src,path,row=entry
    blob=clip(task,row) if path is None else path.read_bytes()
    f,t=(unpack(blob,row.get("start",0.),row.get("end")) if path is None else decode(blob,row))
    return f,t,sha256(blob).hexdigest()


def prompt(stem,options):
    letters="ABCD"[:len(options)]
    text=stem+"\n"+"\n".join(f"{c}. {o}" for c,o in zip(letters,options,strict=True))
    return text+END,letters


def prepare_old():
    from concurrent.futures import ThreadPoolExecutor
    torch.set_num_threads(3)
    entries=list(old())
    out=OUT/"cache"
    out.mkdir(parents=True,exist_ok=True)
    runner=ReplayRunner(VideoRunner())
    try:
        with torch.no_grad(), ThreadPoolExecutor(2) as pool:
            jobs={}
            todo=[(j,e) for j,e in enumerate(entries) if not (out/f"{j}.npz").exists()]
            for n,(j,e) in enumerate(todo):
                for a,b in todo[n:n+3]:
                    if a not in jobs:
                        jobs[a]=pool.submit(prepare,b)
                phase,task,i,src,_,row=e
                frames,times,h=jobs.pop(j).result()
                text,choices=prompt(row["question"],row["candidates"])
                ids,span=runner.prompt(text,times)
                visual=runner.encode(frames)[0]
                score=runner.score(ids,span,visual)
                scores=runner.predict(runner.inputs(ids,visual,list(range(512))),choices)[1]
                tmp=out/f"{j}.part.npz"
                np.savez(tmp,v=visual.cpu().numpy(),ids=ids.cpu().numpy(),weights=score,
                         full=np.asarray(scores),label=row["candidates"].index(row["answer"]),
                         sha=h,src=src,phase=phase,task=TASKS.index(task),index=i)
                tmp.replace(out/f"{j}.npz")
                if (n+1)%16==0 or not n:
                    print(j,task,"encoded",n+1,"of",len(todo),flush=True)
    finally:
        runner.close()


if __name__=="__main__":
    prepare_old()
