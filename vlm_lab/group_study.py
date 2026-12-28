"""GQA name queries and separate left-to-right disambiguation trials."""
import json
from pathlib import Path
import hashlib
import argparse
from collections import defaultdict

from .grounding import Grounder, NAMES, Target
from .get_base import MODEL as BASE
from .get_grounding import MODEL as TINY
from .studio_io import decode_image

ROOT = Path('data/gqa')
OUT = Path('runs/group')
PUBLIC = Path('examples/chat')


def read(path):
    return json.loads(path.read_bytes())


def rect(s, obj):
    x, y, w, h = [obj[k] for k in ("x", "y", "w", "h")]
    return [x/s["width"], y/s["height"], (x+w)/s["width"], (y+h)/s["height"]]


def cases():
    archive = read(PUBLIC/"grounding-study.json")
    old = [dict(image=r["image"], query=r["query"][:-4], references=[r["reference"]], group="old")
           for r in archive if r["split"] == "test"]
    assert all(x["query"] in NAMES for x in old)
    pairs = [r for k in ("detail/fit","detail/hold","fusion/pairs","refine/pairs")
             for r in read(ROOT/(k+".json"))]
    rows = sorted(pairs, key=lambda p: hashlib.sha256(p["image"].encode()).digest())
    names = {v:k for k,v in reversed(list(NAMES.items()))}
    questions = read(ROOT/"val_balanced_questions.json")
    obj_ids = {r["image"]:next(iter(questions[r["items"][0]["qid"]]["annotations"]["question"].values()))
               for r in rows}
    del questions
    scenes = read(ROOT/"val_sceneGraphs.json")
    neutral = []
    for row in rows:
        image = row["image"]
        scene = scenes[image]
        obj = scene["objects"][obj_ids[image]]
        if obj["name"] in names:
            neutral.append(dict(image=image, query=names[obj["name"]], references=[rect(scene, obj)], group="new"))
        if len(neutral)==128:
            break
    used = {r["image"] for r in old+neutral}
    assert len(used) == 256
    groups = []
    for row in rows:
        image = row["image"]
        if image in used:
            continue
        scene = scenes[image]
        grouped = defaultdict(list)
        for obj in scene["objects"].values():
            grouped[obj["name"]].append(rect(scene,obj))
        # Define a visible ordering. No detector is run during query construction.
        candidates = []
        for noun, boxes in grouped.items():
            if noun not in names or not 2 <= len(boxes) <= 5:
                continue
            boxes.sort(key=lambda b: b[0]+b[2])
            if min((c-a)*(d-b) for a,b,c,d in boxes)<.001:
                continue
            x = [(a+c)/2 for a,b,c,d in boxes]
            if min(b-a for a,b in zip(x,x[1:])) < .05:
                continue
            candidates.append((noun, boxes))
        if candidates:
            noun, boxes = sorted(candidates, key=lambda x: (-len(x[1]), x[0]))[0]
            groups.append(dict(image=image, query=names[noun], references=boxes, group="order"))
    return old + neutral + groups


def infer(model, device="cuda"):
    import torch
    torch.set_num_threads(3 if device=="cuda" else 10)
    OUT.mkdir(exist_ok=True, parents=True)
    data = cases()
    path = OUT/(model+("-cpu" if device=="cpu" else "")+".jsonl")
    completed = [json.loads(line)["image"] for line in path.read_bytes().splitlines()] if path.exists() else []
    assert completed == [x["image"] for x in data[:len(completed)]]
    if len(completed)==len(data):
        return
    run = Grounder(device=device,model=BASE if model=="base" else TINY)
    paths = {p.stem:p for p in ROOT.rglob("*.jpg")}
    with path.open("a",encoding="utf8") as f:
        for i, row in enumerate(data[len(completed):],len(completed)+1):
            name = row["query"]
            image = decode_image(paths[row["image"]].read_bytes())
            items = run.detect(image, Target(name, NAMES[name]))
            print(json.dumps(dict(image=row["image"], items=items)),file=f,flush=True)
            if i%10==0 or i==len(data):
                print(model,i,len(data),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("method",choices=["base","tiny"])
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    args=parser.parse_args()
    infer(args.method,args.device)
