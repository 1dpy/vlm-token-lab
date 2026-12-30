"""New Perception Test clips. The sampler never inspects reference answers."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, crc32
import numpy as np

from .r27_data import key as previous, dump
from .r27_results import check, hist, lines, load

ROOT=Path("data/r28")
OUT=Path("runs/r28")
PUBLIC=Path("examples/retention")
N=192


def key(name):
    return sha256(("r28/v1/"+name).encode()).hexdigest()


def history():
    old=lines(Path("examples/adaptive/videos.jsonl"))
    files=hist()[0]|{r["sha"] for r in old}
    check(len(files)==2786,"Incomplete prior history")
    return files,{r["frames"] for r in old}


def select_rows():
    from .change_data import sources,metadata
    excluded={name for _,name,_,_ in sources()}
    last=set(load(Path("examples/adaptive/plan.json"))["sources"])
    check(len(excluded)==256 and len(last)==128,"Prior partitions")
    pool=metadata()  # also excludes the R25 identifiers
    check(len({name for name in pool if previous(name) in last})==128,"Unresolved prior IDs")
    names=sorted((name for name in pool if name not in excluded and
                  previous(name) not in last and len(pool[name])>=3), key=key)
    rows=[dict(name=name,questions=pool[name][:4]) for name in names[:N]]
    check(len(rows)==N and all(len(set(q["options"]))==3 for r in rows for q in r["questions"]),
          "Unexpected choices")
    return rows


def download():
    from .change_data import Videos,member
    from .change_frames import sample
    rows=select_rows()
    path=ROOT/"questions.json"
    if path.exists():
        check(load(path)==rows,"Changed source list")
    else:
        dump(path,rows)
    z=Videos()
    with ZipFile(z) as f:
        info={i.filename:i for i in f.infolist()}
    jobs=[(r["name"],info["videos/"+r["name"]+".mp4"]) for r in rows]
    print(len(rows),sum(len(r["questions"]) for r in rows),"questions",sum(x.compress_size for _,x in jobs),"bytes",flush=True)
    folder=ROOT/"video"
    folder.mkdir(exist_ok=True,parents=True)
    old,signatures=history()
    def fetch(job):
        name,entry=job
        p=folder/(name+".mp4")
        blob=p.read_bytes() if p.exists() else member(z.url,entry)
        check(len(blob)==entry.file_size and crc32(blob)==entry.CRC,"Video CRC")
        h=sha256(blob).hexdigest()
        if not p.exists():
            tmp=p.with_suffix(".part")
            tmp.write_bytes(blob)
            tmp.replace(p)
        out=p.with_suffix(".npz")
        if not out.exists():
            frames,times=sample(blob)
            tmp=p.with_suffix(".tmp.npz")
            np.savez(tmp,frames=frames,times=times,sha=h)
            tmp.replace(out)
        with np.load(out,allow_pickle=False) as x:
            check(str(x["sha"])==h and len(x["frames"])==8,"Corrupt sample")
            return h,sha256(x["frames"].tobytes()).hexdigest()
    with ThreadPoolExecutor(8) as pool:
        for n,j in enumerate(as_completed([pool.submit(fetch,v) for v in jobs]),1):
            h,s=j.result()
            check(h not in old and s not in signatures,"Seen input")
            old.add(h)
            signatures.add(s)
            if n%8==0:
                print(n,"/",N,flush=True)


if __name__=="__main__":
    download()
