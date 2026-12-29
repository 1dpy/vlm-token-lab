"""GPU integration test on the same 24 sources as the paired latency runs."""
from hashlib import sha256
import json

import torch
from .bridge_data import PUBLIC, items, TASKS
from .bridge_study import clip, inputs
from .media import VideoRunner
from .replay_runner import ReplayRunner
from .studio_engine import run_video


def main():
    torch.set_num_threads(4)
    data = {(t,i):r for t in TASKS for i,r in items(t)}
    records = [json.loads(line) for line in (PUBLIC/"scores.jsonl").read_bytes().splitlines()]
    known = {(r["task"],r["idx"]):r for r in records}
    runner = VideoRunner()
    graph = ReplayRunner(runner)
    schema = json.loads((PUBLIC/"latency.json").read_bytes())
    if len(schema)!=24:
        raise ValueError("Expected all timing samples")
    try:
        for n,trial in enumerate(schema,1):
            key = trial["task"],trial["idx"]
            record = known[key]
            row = data[key]
            blob = clip(key[0],row)
            if sha256(blob).hexdigest()!=record["sha"]:
                raise ValueError("Source file changed")
            call = inputs(blob,row)
            for mode in ("four","bridge"):
                out = run_video(graph,*call,mode+"_only",{})
                if out["scores"][1]!=record["scores"][mode] or out[mode]["anchors"]!=record["anchors"]:
                    raise ValueError(("Studio vs archive",key,mode))
                if mode=="four":
                    eager = run_video(runner,*call,"four_only",{})
                    if eager["scores"]!=out["scores"] or eager["kept"]!=out["kept"]:
                        raise ValueError(("Eager vs replay",key))
            if n%4==0:
                print(n,"verified",flush=True)
    finally:
        graph.close()


if __name__=="__main__":
    main()
