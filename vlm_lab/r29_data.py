"""Selection uses official splits, filenames, prompts and counts, never answer quality."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
from pathlib import Path
import argparse
import json
import re
from zipfile import ZipFile,crc32

import numpy as np
from .r27_data import dump,key as id27
from .r27_results import load,lines,check
from .r28_data import history as previous,key as id28
from .change_data import BASE,Videos,metadata,sources
from .gqa import Archive,fetch,member
from .get_video import get

ROOT=Path("data/r29")
OUT=Path("runs/r29")
PUBLIC=Path("examples/correctness")
SIZES={"fit":256,"dev":64,"test":224}
TRAIN={"misc/cut_frame_mapping_train.json":"cbea6c721fd150f861ec6fe8e7ff005792f754df1359b1364349b5abcaab6cc4",
       "zip_data/train_annotations.zip":"9eaa6aad3fabdf4cde4955f333cfddf3b9e6839c5abcb271afa410870f640d78"}


def key(name):
    return sha256(("r29/v1/"+name).encode()).hexdigest()


def stem(q):
    return " ".join(q["question"].lower().split())


def held(q):
    return int(key("stem/"+stem(q)),16)%5==0


def history():
    h,s=previous()
    for name in ("video","objects"):
        rows=lines(Path("examples/retention")/(name+".jsonl"))
        h.update(r["sha"] for r in rows)
        s.update(r["frames"] for r in rows)
    s.update(r["frames"] for r in lines(Path("examples/changes/scores.jsonl")))
    check(len(h)==3154,"Missing historical files")
    return h,s


def take(pool,n):
    names=sorted((name for name in pool if len(pool[name])>=3),key=key)[:n]
    rows=[dict(name=k,questions=pool[k][:6]) for k in names]
    check(len(rows)==n and all(len(set(q["options"]))==3 for r in rows for q in r["questions"]),
          "Invalid input")
    return rows


def train_rows():
    for u,h in TRAIN.items():
        get((BASE+u,ROOT/Path(u).name,h))
    cut=load(ROOT/"cut_frame_mapping_train.json")
    with ZipFile(ROOT/"train_annotations.zip") as f:
        parts=re.split(rb'"(video_\d+)": \{"metadata": ',f.read("all_train.json"))
    pool={}
    for n,r in zip(parts[1::2],parts[2::2]):
        if cut.get(n.decode())!=-1:
            continue
        qs=json.JSONDecoder().raw_decode(r.split(b'"mc_question": ',1)[1].decode())[0]
        pool[n.decode()]=[q for q in qs if not held(q)]
    check(len(pool)==2049,"Unexpected training pool")
    rows=take(pool,SIZES["fit"]+SIZES["dev"])
    return dict(fit=rows[:SIZES["fit"]],dev=rows[SIZES["fit"]:])


def test_rows():
    prior={name for _,name,_,_ in sources()}
    a=set(load(Path("examples/adaptive/plan.json"))["sources"])
    b={v[0] for v in load(Path("examples/retention/plan.json"))["video"]["inputs"]}
    pool=metadata()
    removed={n for n in pool if n in prior or id27(n) in a or id28(n) in b}
    check(len(removed)==576,"Prior validation IDs")
    # Malformed MC items cannot uniquely identify a choice by text.
    return take({n:[q for q in qs if len(set(q["options"]))==3]
                 for n,qs in pool.items() if n not in removed},SIZES["test"])


class TrainingArchive(Archive):
    def __init__(self):
        self.url=BASE+"zip_data/train_videos.zip"
        self.tail,self.size=fetch(self.url,"-65536")
        self.pos=0


def download(test=False):
    from .change_frames import sample
    rows={"test":test_rows()} if test else train_rows()
    for split,items in rows.items():
        p=ROOT/(split+".json")
        if p.exists():
            check(load(p)==items,"Changed split")
        else:
            dump(p,items)
        print(split,len(items),sum(len(r["questions"]) for r in items),"questions",flush=True)
    z=Videos() if test else TrainingArchive()
    with ZipFile(z) as f:
        index={Path(i.filename).name:i for i in f.infolist() if i.filename.endswith(".mp4")}
    folder=ROOT/"video"
    folder.mkdir(exist_ok=True,parents=True)
    jobs=[(folder/(r["name"]+".mp4"),index[r["name"]+".mp4"]) for part in rows.values() for r in part]
    print(len(jobs),sum(e.compress_size for p,e in jobs),"bytes",flush=True)
    hashes,signatures=history()
    def obtain(task):
        p,entry=task
        blob=p.read_bytes() if p.exists() else member(z.url,entry)
        check(len(blob)==entry.file_size and crc32(blob)==entry.CRC,"Bad CRC")
        h=sha256(blob).hexdigest()
        if not p.exists():
            tmp=p.with_suffix(".part")
            tmp.write_bytes(blob)
            tmp.replace(p)
        dest=p.with_suffix(".npz")
        if not dest.exists():
            x,t=sample(blob)
            tmp=p.with_suffix(".tmp.npz")
            np.savez(tmp,frames=x,times=t,sha=h)
            tmp.replace(dest)
        with np.load(dest,allow_pickle=False) as pack:
            check(str(pack["sha"])==h and len(pack["frames"])==8,"Wrong frames")
            return h,sha256(pack["frames"].tobytes()).hexdigest()
    with ThreadPoolExecutor(9) as pool:
        for i,f in enumerate(as_completed([pool.submit(obtain,j) for j in jobs]),1):
            h,s=f.result()
            check(h not in hashes and s not in signatures,"Duplicate source")
            hashes.add(h)
            signatures.add(s)
            if i%16==0:
                print(i,"/",len(jobs),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--test",action="store_true")
    download(parser.parse_args().test)
