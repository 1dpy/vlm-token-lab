"""Object Existence task from MVBench. Exclude historical CLEVRER files by name."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from zipfile import ZipFile,crc32
import numpy as np
from .r28_data import ROOT,history,key,dump,check,load
from .gqa import Archive,fetch as get_range

DIGEST="2bb290258243c7dafe57042768d491e6a239d30d0ff74d0f163a989c60f69620"
M=176


class Original(Archive):
    """Two filenames are missing from the MVBench distribution."""
    def __init__(self):
        self.url="https://data.csail.mit.edu/clevrer/videos/validation/video_validation.zip"
        self.tail,self.size=get_range(self.url,"-65536")
        self.pos=0


def select_rows():
    from .direction_data import METADATA,DIGEST as directions
    from .position_check import ROOT as old,FILE,HASH
    from .bridge_data import DATA,URL,HASHES,get
    used=set()
    for p,d in [(METADATA,directions),(old/FILE,HASH),(DATA/"moving_attribute.json",HASHES["moving_attribute"])]:
        get((URL+"json/"+p.name,p,d))
        used.update(r["video"] for r in load(p))
    p=DATA/"object_existence.json"
    get((URL+"json/"+p.name,p,DIGEST))
    rows={}
    for i,q in enumerate(load(p)):
        name=q["video"]
        if name in used or name in rows:
            continue
        check("/" not in name and name.endswith(".mp4") and len(set(q["candidates"]))==3,"Bad MVBench row")
        rows[name]=dict(name=name[:-4],questions=[dict(id=i,question=q["question"],
            options=q["candidates"],answer_id=q["candidates"].index(q["answer"]))])
    check(len(used)==575 and len(rows)==M,"Unexpected transfer sources")
    return sorted(rows.values(),key=lambda r:key(r["name"]))


def download():
    from .bridge_data import Remote,member
    from .change_frames import sample
    rows=select_rows()
    folder=ROOT/"objects"
    folder.mkdir(exist_ok=True,parents=True)
    path=ROOT/"objects.json"
    if path.exists():
        check(load(path)==rows,"Changed transfer sample")
    else:
        dump(path,rows)
    z=Remote("clevrer")
    with ZipFile(z) as f:
        index={x.filename.split("/")[-1]:x for x in f.infolist() if x.filename.endswith(".mp4")}
    old,frames=history()
    def fetch(r):
        p=folder/(r["name"]+".mp4")
        entry=index[p.name]
        raw=p.read_bytes() if p.exists() else member(url,entry)
        check(len(raw)==entry.file_size and crc32(raw)==entry.CRC,"Bad transfer file")
        h=sha256(raw).hexdigest()
        if not p.exists():
            tmp=p.with_suffix(".part")
            tmp.write_bytes(raw)
            tmp.replace(p)
        dest=p.with_suffix(".npz")
        if not dest.exists():
            x,t=sample(raw)
            tmp=p.with_suffix(".tmp.npz")
            np.savez(tmp,frames=x,times=t,sha=h)
            tmp.replace(dest)
        with np.load(dest,allow_pickle=False) as x:
            check(str(x["sha"])==h and len(x["frames"])==8,"Invalid transfer sample")
            return h,sha256(x["frames"].tobytes()).hexdigest()
    primary=[r for r in rows if r["name"]+".mp4" in index]
    extra=[r for r in rows if r not in primary]
    check({r["name"] for r in extra}=={"video_11971","video_13373"},"Distribution changed")
    n=0
    url=z.url
    for part in [primary,extra]:
        if part is extra:
            z=Original()
            url=z.url
            with ZipFile(z) as f:
                index={x.filename.split("/")[-1]:x for x in f.infolist() if x.filename.endswith(".mp4")}
            control=folder/(primary[0]["name"]+".mp4")
            check(member(url,index[control.name])==control.read_bytes(),"Distribution mismatch")
        with ThreadPoolExecutor(5) as pool:
            for h,s in pool.map(fetch,part):
                check(h not in old and s not in frames,"Repeated transfer video")
                old.add(h)
                frames.add(s)
                n+=1
                if n%16==0:
                    print(n,"/",M,flush=True)


if __name__=="__main__":
    download()
