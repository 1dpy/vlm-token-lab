"""Development only. Reuse R23 answers on earlier clips, never R24 labels."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch

from .bridge_data import DATA, PUBLIC, TASKS
from .bridge_study import clip, unpack
from .semantic_encoder import Encoder
from .semantic_data import OUT


def prompts(q, options):
    return [q]+[x.lower().strip() for x in options]+[
        "a video of "+x.lower().strip() for x in options]+[
        q.lower().strip()+" "+x.lower().strip() for x in options]


def main():
    torch.set_num_threads(4)
    model = Encoder()
    print(float(model.model.logit_scale.exp().detach()), flush=True)
    target = OUT/"dev16"
    target.mkdir(parents=True,exist_ok=True)
    old = [json.loads(l) for l in (PUBLIC/"scores.jsonl").read_bytes().splitlines()]
    for task,n in zip(TASKS,(96,96,32)):
        data = json.loads((DATA/(task+".json")).read_bytes())
        for j, entry in enumerate([r for r in old if r["task"]==task][:n]):
            idx = entry["idx"]
            where = target/f"{task}_{idx}.npz"
            if not where.exists():
                row = data[idx]
                blob = clip(task,row)
                if sha256(blob).hexdigest()!=entry["sha"]:
                    raise ValueError(idx)
                frames,_ = unpack(blob,row.get("start",0.),row.get("end"))
                v = model.images(frames)
                t = model.texts(prompts(row["question"],row["candidates"]))
                np.savez(where, raw=v@t.T, base=entry["scores"]["four"],
                         a=entry["anchors"], y=entry["answer"], sim=v@v.T)
            if (j+1)%16==0:
                print(task,j+1,flush=True)


if __name__=="__main__":
    main()
