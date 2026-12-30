"""Local feature extraction for official training split only."""
from hashlib import sha256
from pathlib import Path
import time
import numpy as np
import torch
from .r29_data import ROOT,OUT,key,load,check,SIZES,held
from .temporal_data import fingerprint
from .change_frames import read
from .correctness import extract
from .media import VideoRunner
from .replay_runner import ReplayRunner
from .retention import resume,positions,probe


def media(r):
    path=ROOT/"video"/r["name"]
    frames,t,h,s=read(path.with_suffix(".npz"))
    check(h==sha256(path.with_suffix(".mp4").read_bytes()).hexdigest(),"Source changed")
    check(len(frames)==len(t)==8 and np.all(np.diff(t)>0),"Bad clock")
    return frames,t,h,s


def parity(engine,v,meta,fields,stem):
    ids,span,letters,x,cols,att,kept=meta
    original=resume(engine,x,cols,kept,letters)
    _,_,old,score=probe(engine,ids,span,v,stem)
    check(original==fields["base"].tolist() and kept==positions(score,"region")
          and np.array_equal(old,att.cpu().numpy()),"R28 mismatch")


def version(split):
    return key(fingerprint(Path(__file__).with_name("correctness.py"))+
               fingerprint(Path(__file__))+fingerprint(ROOT/(split+".json")))


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    engine=ReplayRunner(VideoRunner())
    try:
        for split in ("fit","dev"):
            rows=load(ROOT/(split+".json"))
            stamp=version(split)
            check(len(rows)==SIZES[split] and not any(held(q) for r in rows for q in r["questions"]),"Split")
            (OUT/split).mkdir(parents=True,exist_ok=True)
            for i,r in enumerate(rows):
                dest=OUT/split/f"{i}.npz"
                if dest.exists():
                    with np.load(dest,allow_pickle=False) as f:
                        check(str(f["version"])==stamp,"Stale features")
                    continue
                for _ in range(1800):
                    if (ROOT/"video"/(r["name"]+".npz")).is_file():
                        break
                    time.sleep(2)
                frames,t,h,s=media(r)
                v=engine.encode(frames)[0]
                features=[]
                for j,q in enumerate(r["questions"]):
                    fields,meta=extract(engine,v,t,q["question"],q["options"])
                    if j==0:
                        parity(engine,v,meta,fields,q["question"])
                    if split=="dev":
                        ids,_,letters=meta[:3]
                        fields["full"]=engine.predict(engine.inputs(ids,v,list(range(512))),letters)[1]
                    features.append(fields)
                tmp=dest.with_suffix(".tmp.npz")
                np.savez(tmp,version=stamp,sha=h,frames=s,
                         **{k:np.stack([f[k] for f in features]) for k in features[0]})
                tmp.replace(dest)
                if not i or (i+1)%16==0:
                    print(split,i+1,len(rows),flush=True)
    finally:
        engine.close()


if __name__=="__main__":
    main()
