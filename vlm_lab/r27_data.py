"""Source-disjoint R27 cohorts. No model or label is used to choose test IDs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, crc32

ROOT = Path("data/r27")
OUT = Path("runs/r27")
PUBLIC = Path("examples/adaptive")
TASKS = ("fine_grained_action","object_interaction","action_prediction","action_sequence")
N_VIDEO = 128
N_IMAGE = 48


def key(name):
    return sha256(("r27/v1/"+name).encode()).hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n","utf8")
    tmp.replace(path)


def old():
    """64 fit + 16 development clips per task, one clip per independent source."""
    from .bridge_data import items
    from .semantic_data import rows
    seen=set()
    for task in TASKS:
        if task in TASKS[:2]:
            data=[(key(r["video"]),i,None,r) for i,r in items(task)]
        else:
            data=[(src,i,path,r) for t,i,src,path,r in rows() if t==task]
        selected=[]
        for s,i,path,r in sorted(data,key=lambda v:key(task+"/"+v[0])):
            if s in seen or key(r["video"]) in seen:
                continue
            seen.update([s,key(r["video"])])
            selected.append((s,i,path,r))
            if len(selected)==80:
                break
        if len(selected)!=80:
            raise ValueError(task)
        for j,(s,i,path,r) in enumerate(selected):
            yield ("fit" if j<64 else "dev"),task,i,s,path,r


def video_inputs():
    from .change_data import metadata,sources
    # Recreate the original split even in a clean directory without raw R26 clips.
    exclude={name for _,name,_,_ in sources()}
    if len(exclude)!=256:
        raise ValueError("Historical split")
    pool=metadata()  # also removes all R25 videos
    avail=[name for name,v in pool.items() if name not in exclude and len(v)>=3]
    rows=[]
    for name in sorted(avail,key=key)[:N_VIDEO]:
        questions=pool[name][:4]
        if any(len(set(q["options"]))!=3 for q in questions):
            raise ValueError("Malformed input")
        rows.append(dict(name=name,questions=questions))
    if len(rows)!=N_VIDEO:
        raise ValueError("Missing input")
    return rows


def fetch_video():
    from .change_data import Videos,member
    from .change_frames import sample
    import numpy as np
    rows=video_inputs()
    dump(ROOT/"questions.json",rows)
    z=Videos()
    with ZipFile(z) as f:
        index={e.filename:e for e in f.infolist()}
    folder=ROOT/"video"
    folder.mkdir(parents=True,exist_ok=True)
    info=[index["videos/"+r["name"]+".mp4"] for r in rows]
    print(len(rows),sum(len(r["questions"]) for r in rows),"questions",sum(x.compress_size for x in info),"bytes",flush=True)
    def fetch(t):
        r,item=t
        name=r["name"]
        raw=folder/(name+".mp4")
        blob=raw.read_bytes() if raw.exists() else member(z.url,item)
        if len(blob)!=item.file_size or crc32(blob)!=item.CRC:
            raise ValueError("CRC")
        if not raw.exists():
            raw.with_suffix(".part").write_bytes(blob)
            raw.with_suffix(".part").replace(raw)
        dest=folder/(name+".npz")
        if not dest.exists():
            x,times=sample(blob)
            tmp=dest.with_suffix(".part.npz")
            np.savez(tmp,frames=x,times=times,sha=sha256(blob).hexdigest())
            tmp.replace(dest)
    with ThreadPoolExecutor(4) as pool:
        for j,_ in enumerate(pool.map(fetch,zip(rows,info)),1):
            if j%8==0:
                print(j,"/ 128",flush=True)


def fetch_image():
    from .sealed import ROOT as gqa,prior,read
    from .gqa import make_pairs
    from .group_hold import fetch
    before=prior()+read(gqa/"final/queries.json")
    used={r["image"] for r in before}
    if len(used)!=1000:
        raise ValueError("Prior images")
    pool=make_pairs(read(gqa/"val_balanced_questions.json"),read(gqa/"val_sceneGraphs.json"),1200)
    pairs=sorted((p for p in pool if p["image"] not in used),key=lambda p:key(p["image"]))[:N_IMAGE]
    if len(pairs)!=N_IMAGE:
        raise ValueError("Missing image source")
    fetch(pairs,ROOT/"image")
    if len({p["sha256"] for p in before+pairs})!=1000+N_IMAGE:
        raise ValueError("Overlapping image content")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("image","video","old"))
    mode=parser.parse_args().mode
    if mode=="old":
        print(len(list(old())))
    elif mode=="image":
        fetch_image()
    else:
        fetch_video()
