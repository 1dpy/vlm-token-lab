"""Additional same-category evaluation, excluding all earlier GQA images."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile,crc32

from .group_study import ROOT, OUT, rect, read, NAMES

DEST=ROOT/"instances"


def cases():
    seen={row["image"] for name in ("pairs","detail/fit","detail/hold","fusion/pairs","refine/pairs")
          for row in read(ROOT/(name+".json"))}
    assert len(seen)==440
    graphs=read(ROOT/"val_sceneGraphs.json")
    names={v:k for k,v in reversed(list(NAMES.items()))}
    records=[]
    for key in sorted(set(graphs)-seen,key=lambda x:hashlib.sha256(("lab18-hold"+x).encode()).digest()):
        scene=graphs[key]
        groups=defaultdict(list)
        for obj in scene["objects"].values():
            groups[obj["name"]].append(rect(scene,obj))
        candidates=[]
        for noun,boxes in groups.items():
            if noun not in names or not 2<=len(boxes)<=5:
                continue
            boxes.sort(key=lambda b:b[0]+b[2])
            centers=[(a+c)/2 for a,b,c,d in boxes]
            if min((c-a)*(d-b) for a,b,c,d in boxes)<.001:
                continue
            if min(b-a for a,b in zip(centers,centers[1:]))<.05:
                continue
            candidates.append((noun,boxes))
        if candidates:
            noun,boxes=min(candidates,key=lambda x:(-len(x[1]),x[0]))
            records.append(dict(image=key,query=names[noun],references=boxes,group="order"))
        if len(records)==96:
            break
    assert len(records)==96
    return records


def fetch(inputs=None,dest=DEST):
    from .gqa import Archive, member
    from .studio_io import decode_image
    if inputs is None:
        inputs=cases()
    dest.mkdir(parents=True,exist_ok=True)
    local={p.stem:p for p in ROOT.rglob("*.jpg")}
    src=Archive("images.zip")
    with ZipFile(src) as z:
        files={Path(f.filename).stem:f for f in z.infolist() if f.filename.endswith(".jpg")}
    def save(row):
        f=files[row["image"]]
        path=dest/(row["image"]+".jpg")
        data=local[row["image"]].read_bytes() if row["image"] in local else member(src.url,f)
        if crc32(data)!=f.CRC:
            raise ValueError("Corrupt image "+path.name)
        decode_image(data)
        if not path.exists():
            path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()
    def attempt(row):
        try:
            row["sha256"]=save(row)
        except OSError as err:
            print(row["image"],type(err).__name__,flush=True)
    for _ in range(4):
        todo=[row for row in inputs if "sha256" not in row]
        if not todo:
            break
        with ThreadPoolExecutor(3) as pool:
            for i,_ in enumerate(pool.map(attempt,todo),1):
                if i%8==0:
                    print("verified",sum("sha256" in r for r in inputs),flush=True)
    if any("sha256" not in r for r in inputs):
        raise RuntimeError("Incomplete fixed sample. Rerun fetch to resume.")
    (dest/"queries.json").write_text(json.dumps(inputs),encoding="utf8")


def infer():
    import torch
    from .grounding import Grounder,Target
    from .get_base import MODEL
    from .studio_io import decode_image
    torch.set_num_threads(3)
    queries=read(DEST/"queries.json")
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/"hold.jsonl"
    prev=[json.loads(x) for x in path.read_bytes().splitlines()] if path.exists() else []
    assert [{k:r[k] for k in queries[0]} for r in prev]==queries[:len(prev)]
    if len(queries)==len(prev):
        return
    tiny=Grounder()
    base=Grounder(model=MODEL)
    with path.open("a",encoding="utf8") as f:
        for i,row in enumerate(queries[len(prev):],len(prev)+1):
            data=(DEST/(row["image"]+".jpg")).read_bytes()
            assert hashlib.sha256(data).hexdigest()==row["sha256"]
            image=decode_image(data)
            req=Target(row["query"],NAMES[row["query"]])
            record=dict(**row,tiny=tiny.detect(image,req),base=base.detect(image,req))
            print(json.dumps(record,separators=(",",":")),file=f,flush=True)
            if i%4==0:
                print("hold",i,flush=True)


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["fetch"]:
        fetch()
    elif sys.argv[1:]==["infer"]:
        infer()
    else:
        raise SystemExit("Use fetch or infer")
