"""Prepare fixed, application-only evaluation galleries from the local public GQA copies."""
import hashlib
import json
from pathlib import Path

from PIL import Image
import numpy as np

GALLERIES = {
    "A": ("r32/image",),
    "B": ("r34","gqa/actions-rank","gqa/instances","gqa/attribute-confirm"),
}
OLD = ("r36","r35","r33")
WORK = Path("runs/album-review")
PUBLIC = Path("examples/library")
SEED = "album-review-3765"


def fingerprint(path):
    import cv2
    with Image.open(path) as im:
        im.draft("L",(128,128))
        small=np.asarray(im.convert("L").resize((32,32)),np.float32)
    low=cv2.dct(small)[:8,:8].ravel()[1:]
    return int.from_bytes(np.packbits(low>np.median(low)).tobytes(),"big")


def select():
    WORK.mkdir(exist_ok=True,parents=True)
    old_ids=set()
    digest=set()
    phashes=[]
    audit={}
    for folder in OLD+GALLERIES["A"]+GALLERIES["B"]:
        previous=folder in OLD
        held=[]
        excluded={"id":0,"sha":0,"near":0}
        for path in sorted((Path("data")/folder).glob("*.jpg")):
            h=hashlib.sha256(path.read_bytes()).hexdigest()
            ph=fingerprint(path)
            why=("id" if path.name in old_ids else "sha" if h in digest else
                 "near" if not previous and any((ph^a).bit_count()<7 for a in phashes) else "")
            if not previous and why:
                excluded[why]+=1
                continue
            old_ids.add(path.name)
            digest.add(h)
            phashes.append(ph)
            held.append((path.name,h))
        if not previous:
            if not held:
                raise RuntimeError("Missing GQA collection: "+folder)
            held.sort(key=lambda row:hashlib.sha256((SEED+row[0]).encode()).digest())
            n=64 if folder in GALLERIES["A"] else 16
            audit[folder]=dict(size=len(held),excluded=excluded,targets=[x[0] for x in held[:n]],
                               fingerprint=hashlib.sha256(json.dumps(held).encode()).hexdigest(),
                               names=[x[0] for x in held])
    (WORK/"selection.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    return audit


def summary(data):
    return {key:{k:v for k,v in row.items() if k!="names"} for key,row in data.items()}


if __name__=="__main__":
    for k,v in select().items():
        print(k,v["size"],v["excluded"])
