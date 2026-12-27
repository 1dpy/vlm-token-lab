"""Fetch one additional disjoint paired sample to check delayed compression."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile,crc32

from PIL import Image

from .gqa import ROOT, Archive,make_pairs,member

FOLDER=ROOT/"refine"
N=32


def choose():
    read=lambda p: json.loads(p.read_bytes())
    old=read(ROOT/"pairs.json")+read(ROOT/"detail/fit.json")+read(ROOT/"detail/hold.json")+read(ROOT/"fusion/pairs.json")
    seen={p["image"] for p in old}
    if len(seen)!=408:
        raise ValueError("Unexpected prior sources")
    pool=make_pairs(read(ROOT/"val_balanced_questions.json"),read(ROOT/"val_sceneGraphs.json"),len(seen)+N)
    pairs=[p for p in pool if p["image"] not in seen][:N]
    if len(pairs)!=N or len({p["image"] for p in pairs})!=N:
        raise ValueError("Insufficient fresh sources")
    for p in pairs:
        p["split"]="refine"
    return pairs,{p["sha256"] for p in old}


def main():
    pairs,used=choose()
    FOLDER.mkdir(exist_ok=True,parents=True)
    src=Archive("images.zip")
    with ZipFile(src) as z:
        lookup={Path(f.filename).stem:f for f in z.infolist() if f.filename.endswith(".jpg")}

    def fetch(p):
        name=p["image"]
        target=FOLDER/(name+".jpg")
        info=lookup[name]
        try:
            data=target.read_bytes() if target.exists() else member(src.url,info)
            if crc32(data)!=info.CRC:
                raise ValueError("Corrupted image "+name)
            with Image.open(BytesIO(data)) as im:
                im.verify()
            if not target.exists():
                target.write_bytes(data)
            p["sha256"]=hashlib.sha256(data).hexdigest()
        except OSError as e:
            print(name,type(e).__name__,flush=True)

    for i in range(3):
        jobs=[p for p in pairs if "sha256" not in p]
        if not jobs:
            break
        with ThreadPoolExecutor(5) as pool:
            for j,_ in enumerate(pool.map(fetch,jobs),1):
                if j%8==0:
                    print("round",i,j,len(jobs),flush=True)
    hashes={p["sha256"] for p in pairs}
    if hashes&used or len(hashes)!=N:
        raise ValueError("Duplicate images")
    (FOLDER/"pairs.json").write_text(json.dumps(pairs),encoding="utf8")
    print(N,"new image pairs ready",flush=True)


if __name__=="__main__":
    main()
