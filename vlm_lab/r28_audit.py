"""Supplementary near-copy screen. Needs the original R26 and R27 frame caches."""
from pathlib import Path
from hashlib import sha256
import numpy as np
from PIL import Image
from .r28_data import ROOT,OUT,dump,load,check
from .r27_results import lines


def signature(path,expected):
    with np.load(path,allow_pickle=False) as z:
        a=z["frames"]
        check(len(a)==8 and sha256(a.tobytes()).hexdigest() in expected,"Unrecognized frame cache")
    images=np.stack([np.asarray(Image.fromarray(x).convert("L").resize((9,8),Image.Resampling.LANCZOS))
                     for x in a])
    return int.from_bytes(np.packbits(images[:,:,1:]>images[:,:,:-1]).tobytes(),"big")


def distances(a,b=None):
    d=[(x^y).bit_count() for i,x in enumerate(a) for y in (a[:i] if b is None else b)]
    return dict(pairs=len(d),min_bits=min(d),at_most_25=sum(x<=25 for x in d))


def main():
    plan=load(OUT/"plan.json")
    def folder(p,expected):
        files=sorted(Path(p).glob("*.npz"))
        check(len(files)==len(expected),"Missing baseline frames")
        return [signature(path,expected) for path in files]
    old=folder("runs/changes/new",{x["frames"] for x in lines(Path("examples/changes/scores.jsonl"))})
    old+=folder("data/r27/video",{x["frames"] for x in lines(Path("examples/adaptive/videos.jsonl"))})
    a,b=(folder(ROOT/k,{v[2] for v in plan[k]["inputs"]}) for k in ("video","objects"))
    out=dict(bits=512,historical=len(old),video_prior=distances(a,old),video_internal=distances(a),
             objects_internal=distances(b),objects_prior=distances(b,old+a))
    dump(OUT/"screen.json",out)
    print(out)


if __name__=="__main__":
    main()
