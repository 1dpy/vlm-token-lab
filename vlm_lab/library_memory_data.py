"""New, topic-dense photo gallery. Only fetch unseen GQA members, never weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from .library_expand_data import PRIOR, FOLDERS
from .library_rerank_data import fingerprint, PUBLIC

ROOT=Path("runs/photo-memory")
ALBUM=Path("data/photo-memory")
TOPICS=("train","dog","pizza","umbrella","skateboard","airplane","elephant","surfboard")
N=48
MANIFEST=PUBLIC/"memory-queries.json"


def prior():
    return [p for folder in PRIOR+FOLDERS+("gqa",) for p in sorted(Path("data",folder).glob("*.jpg"))]


def select():
    paths=prior()
    prior_ids={p.stem for p in paths}
    graphs=json.loads(Path("data/gqa/val_sceneGraphs.json").read_bytes())
    reserved=set(prior_ids)
    members={}
    for topic in TOPICS:
        matches=[k for k,g in graphs.items() if k not in reserved
                 and any(o["name"]==topic for o in g["objects"].values())]
        matches.sort(key=lambda k:sha256(f"memory-4a415fc/{topic}/{k}".encode()).digest())
        assert len(matches)>=N
        members[topic]=matches[:N]
        reserved.update(matches[:N])
    ROOT.mkdir(exist_ok=True,parents=True)
    plan=ROOT/"plan.json"
    if plan.exists():
        assert json.loads(plan.read_bytes())==members
    else:
        plan.write_text(json.dumps(members),encoding="utf8")
    return members


def fetch(members):
    from . import r33_data
    ALBUM.mkdir(exist_ok=True,parents=True)
    missing=[k for names in members.values() for k in names if not (ALBUM/(k+".jpg")).exists()]
    if not missing:
        return
    dest=r33_data.ROOT
    try:
        r33_data.ROOT=ALBUM
        print("New GQA members",len(missing),flush=True)
        read=r33_data.downloader()
        with ThreadPoolExecutor(max_workers=5) as pool:
            for i,_ in enumerate(pool.map(read,missing),1):
                if i%24==0 or i==len(missing):
                    print("CRC checked",i,flush=True)
    finally:
        r33_data.ROOT=dest


def screen(members):
    paths=prior()
    phashes=[fingerprint(p) for p in paths]
    seen={sha256(p.read_bytes()).hexdigest() for p in paths}
    groups={}
    for topic,ids in members.items():
        kept=[]
        for name in ids:
            path=ALBUM/(name+".jpg")
            digest=sha256(path.read_bytes()).hexdigest()
            ph=fingerprint(path)
            if digest in seen or any((h^ph).bit_count()<7 for h in phashes):
                continue
            kept.append((path.name,digest))
            seen.add(digest)
            phashes.append(ph)
        assert len(kept)>=24
        groups[topic]=dict(size=len(kept),names=[k for k,h in kept],
                           fingerprint=sha256(json.dumps(kept).encode()).hexdigest())
    out=ROOT/"gallery.json"
    if out.exists():
        assert json.loads(out.read_bytes())==groups
    else:
        out.write_text(json.dumps(groups),encoding="utf8")
    return groups


def attach(lib,groups,build=False):
    from .library_rerank_eval import AuditIndex
    names={n for g in groups.values() for n in g["names"]}
    assert len(names)==sum(g["size"] for g in groups.values())
    lib.index=AuditIndex(ROOT/"index",names)
    if build:
        print(lib.index.build("album",ALBUM,lib.encoder,lib.stop,lambda **kw:None),flush=True)
    lib.index.banks()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch",action="store_true")
    ap.add_argument("--index",action="store_true")
    args=ap.parse_args()
    members=select()
    if args.fetch:
        fetch(members)
    groups=screen(members)
    print({k:g["size"] for k,g in groups.items()},flush=True)
    if args.index:
        from .studio import Studio
        attach(Studio().library,groups,True)
