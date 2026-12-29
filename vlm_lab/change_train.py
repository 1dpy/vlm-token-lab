"""Fit only a small, regularized activation probe on historical R25 clips."""
from hashlib import sha256
import json
import time
import numpy as np

from .change_data import OUT,PUBLIC
from .change_track import fit,score,FEATURES


def train(rows):
    result = {}
    for focus in ("light","device"):
        subset = [r for r in rows if r["kind"]==focus]
        x = np.array([r["features"] for r in subset])
        y = np.array([r["target"] for r in subset])
        folds = np.array([int(r["sha"][:8],16)%5 for r in subset])
        oof = np.zeros(len(y))
        for i in range(5):
            m = folds==i
            head = fit(x[~m],y[~m])
            oof[m] = [score(head,f) for f in x[m]]
        acc = [float(np.mean((oof[y==k]>.5)==k)) for k in (0,1)]
        # No inference from this cue where it failed to discriminate old clips.
        result[focus] = dict(n=len(y),positive=int(y.sum()),recall=acc,balanced=float(np.mean(acc)),
                             enabled=bool(min(acc)>=.50 and np.mean(acc)>=.60),
                             model=fit(x,y))
    return result


def main():
    import cv2
    from .change_track import track
    from .change_frames import read
    from .state_data import rows as old, PUBLIC as previous
    cv2.setNumThreads(1)
    past = [json.loads(s) for s in (previous/"scores.jsonl").read_bytes().splitlines()]
    dev = []
    for i,p,r in old():
        if "lighting device" in r["question"]:
            kind = "light"
            label = int(r["answer"].casefold()=="yes")
        elif "electric device" in r["question"]:
            # This label specifically denotes successful operation.
            kind = "device"
            label = int("device worked" in r["answer"].casefold())
        else:
            continue
        cache = OUT/"old"/f"{i}.npz"
        for _ in range(800):
            if cache.exists():
                break
            time.sleep(1)
        frames,times,h,digest = read(cache)
        if past[i]["sha"]!=h or sha256(p.read_bytes()).hexdigest()!=h:
            raise ValueError("Changed development video")
        data = track(frames)
        dev.append(dict(sha=h,idx=i,kind=kind,target=label,features=data["features"]))
        if len(dev)%16==0:
            print(len(dev),flush=True)
    policy = train(dev)
    PUBLIC.mkdir(parents=True,exist_ok=True)
    (PUBLIC/"train.json").write_text(json.dumps(dev,indent=1,allow_nan=False)+"\n","utf8")
    print({k:(v["balanced"],v["recall"],v["enabled"]) for k,v in policy.items()})


if __name__=="__main__":
    main()
