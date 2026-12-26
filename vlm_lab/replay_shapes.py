"""Synthetic prefix audit. Compare real-token hidden states across candidate padding lengths."""
import json
from pathlib import Path

import torch

from .media import VideoRunner
from .replay_kernels import language
from .temporal_data import ROOT,sources
from .temporal_results import load
from .order_probe import END


@torch.inference_mode()
def scan(r,lo,hi,depth,seed):
    gen=torch.Generator(device="cuda").manual_seed(seed)
    x=torch.randn((1,hi,576),device="cuda",dtype=torch.float16,generator=gen)*.2
    refs=[]
    result={}
    for n in range(hi,lo-1,-1):
        h=language(r.net,x[:,:n],depth)
        key=next((k for k,v in refs if torch.equal(v[:,:n],h)),None)
        if key is None:
            key=n
            refs.append((n,h))
        result[n]=key
    return result


def main():
    runner=VideoRunner()
    folder=Path("runs/replay-probe")
    folder.mkdir(parents=True,exist_ok=True)
    lengths={}
    for s in ("dev","fresh","revisit"):
        data=load(ROOT/s)[1]
        observed=[]
        for p,src in zip(data,sources(s),strict=True):
            for row,item in zip(p["rows"],src["items"],strict=True):
                n=len(runner.prompt(item["question"]+END,row["times"])[0])
                m=len(runner.prompt("Describe this video.",row["times"])[0])
                observed.append((n,m,n-512+len(row["kept"])))
        print(s,[(min(v),max(v)) for v in zip(*observed)],flush=True)
        lengths[s]=observed
    shapes={}
    for group,lo,hi,depth in (("short",288,448,30),("long",640,800,30),("probe",640,800,5)):
        for seed in (20261229,20261230):
            res=scan(runner,lo,hi,depth,seed)
            print(group,seed,[(k,v) for k,v in res.items() if res.get(k+1)!=v][:50],flush=True)
            shapes.setdefault(group,[]).append(res)
            (folder/"shapes.json").write_text(json.dumps(dict(lengths=lengths,shapes=shapes)),encoding="utf8")


if __name__=="__main__":
    main()
