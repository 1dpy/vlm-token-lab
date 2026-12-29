"""End-to-end GPU check of all three UI methods against actual trial scores."""
from hashlib import sha256
import json

import numpy as np
import torch

from .media import VideoRunner
from .replay_runner import ReplayRunner
from .semantic_study import decode
from .semantic_data import rows as samples, ARCHIVES, PUBLIC
from .state_data import rows as transfer, PUBLIC as SECOND, OUT
from .studio_engine import run_video
from .studio_io import validate


def cases():
    scores = {(r["task"],r["idx"]):r for r in
              (json.loads(l) for l in (PUBLIC/"scores.jsonl").read_bytes().splitlines())}
    data = list(samples())
    for task in ARCHIVES:
        for t,i,_,p,r in [c for c in data if c[0]==task][:2]:
            yield p,r,scores[t,i],{"semantic":"fused","peak":"best"}
    saved = SECOND/"scores.jsonl"
    known = [json.loads(s) for s in saved.read_bytes().splitlines()] if saved.exists() else []
    for i,p,r in list(transfer())[:6]:
        rec = known[i] if known else json.loads((OUT/f"clip-{i}.json").read_bytes())
        yield p,r,rec,{"semantic":"r24","peak":"plain_peak","balance":"final"}


def main():
    torch.set_num_threads(4)
    runner = ReplayRunner(VideoRunner())
    count = 0
    try:
        with torch.inference_mode():
            for n,(p,r,saved,methods) in enumerate(cases(),1):
                raw = p.read_bytes()
                if sha256(raw).hexdigest()!=saved["sha"]:
                    raise ValueError("Changed input")
                frames,times = decode(raw,r)
                opts = r["candidates"]
                text = r["question"]+"\n"+"\n".join(f"{c}. {w}" for c,w in zip("ABCD",opts))
                memo = {}
                for method,key in methods.items():
                    q,labels = validate("video",method+"_only",text)
                    out = run_video(runner,frames,times,q,labels,method+"_only",memo)
                    if (out["four"]["anchors"]!=saved["anchors"] or len(out["kept"])!=176
                            or not np.allclose(out["scores"][1],saved["scores"][key],atol=1.e-7,rtol=0)
                            or out["semantic"]["base_scores"]!=saved["scores"]["four"]
                            or (key=="final" and out["compressed"]!=labels[saved["choice"]])):
                        raise ValueError(("Studio parity failure",method,n))
                    count += 1
                print(n,"videos",count,"verified",flush=True)
    finally:
        runner.close()


if __name__=="__main__":
    main()
