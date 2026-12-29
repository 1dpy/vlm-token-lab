"""A single predeclared sensitivity check on unused Moving Count clips, no model adjustment."""
from pathlib import Path
from zipfile import ZipFile,crc32
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from .direction_data import ROOT,URL,records,Clips,member
from .sealed_video import frames
from .sealed import OUT,PUBLIC,digest,read
from .get_video import get
from .moment_results import compare

FILE="moving_count.json"
HASH="a561538a69b2722c96d2b608af488c04db6a0d803b03b49661b8834e9425d245"
DEST=ROOT/"count"
MODES=("full","k176")


def sources():
    get((URL+"json/"+FILE,ROOT/FILE,HASH))
    prior={row["video"] for row in records()}
    rows=[(i,row) for i,row in enumerate(read(ROOT/FILE)) if row["video"] not in prior]
    assert len(rows)==len({r["video"] for _,r in rows})==192
    assert all(len(set(r["candidates"]))==4 for _,r in rows)
    return rows


def fetch():
    DEST.mkdir(parents=True,exist_ok=True)
    rows=sources()
    archive=Clips()
    with ZipFile(archive) as z:
        directory={Path(v.filename).name:v for v in z.infolist()}
    def save(row):
        i,r=row
        name=r["video"]
        assert Path(name).name==name and name.endswith(".mp4")
        file=DEST/name
        info=directory[name]
        blob=file.read_bytes() if file.exists() else member(archive.url,info)
        assert len(blob)==info.file_size and crc32(blob)==info.CRC
        if not file.exists():
            file.write_bytes(blob)
    with ThreadPoolExecutor(5) as pool:
        for j,_ in enumerate(pool.map(save,rows),1):
            if j%16==0:
                print("verified",j,flush=True)


def predict(runner,images,times,question,options):
    from .order_probe import END
    from .one_probe import choose
    from .temporal import mix
    v=runner.encode(images)[0]
    rows=[]
    for shift in range(4):
        text=question+"\n"+"\n".join(f"{s}. {options[(i+shift)%4]}" for i,s in enumerate("ABCD"))
        ids,span=runner.prompt(text+END,times)
        plan=choose(v,runner.score(ids,span,v))
        projected=mix(v,plan,"project")[0]
        assert len(plan.kept)==176
        rows.append({k:runner.predict(runner.inputs(ids,x,kept),"ABCD")[1]
                     for k,x,kept in (("full",v,list(range(512))),("k176",projected,plan.kept))})
    return rows


def run():
    import torch
    from .media import VideoRunner
    from .replay_runner import ReplayRunner
    torch.set_num_threads(4)
    engine=ReplayRunner(VideoRunner())
    folder=OUT/"count"
    folder.mkdir(exist_ok=True,parents=True)
    design=dict(source=HASH,code=digest(Path(__file__).read_bytes().replace(b"\r\n",b"\n")),
                base=read(OUT/"video"/"design.json")["code"])
    marker=folder/"design.json"
    if marker.exists():
        assert read(marker)==design
    marker.write_text(json.dumps(design,indent=2)+"\n",encoding="utf8")
    try:
        with torch.inference_mode():
            for j,(i,r) in enumerate(sources(),1):
                blob=(DEST/r["video"]).read_bytes()
                path=folder/f"{i:03}.json"
                if path.exists():
                    assert read(path)["sha"]==digest(blob)
                    continue
                scores=predict(engine,*frames(blob),r["question"],r["candidates"])
                row=dict(source=i,sha=digest(blob),answer=r["candidates"].index(r["answer"]),scores=scores)
                path.with_suffix(".tmp").write_text(json.dumps(row),encoding="utf8")
                path.with_suffix(".tmp").replace(path)
                if j%8==0:
                    print("checked",j,flush=True)
    finally:
        engine.close()


def aligned(scores):
    x=np.asarray(scores,dtype=float)
    if x.ndim!=2 or len(x)!=x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Require one complete cycle of finite label scores")
    return np.mean([np.roll(row,i) for i,row in enumerate(x)],axis=0)


def summarize(data):
    out={}
    for k in MODES:
        changes=[]
        first=total=mean=ties=0
        for r in data:
            scores=[a[k] for a in r["scores"]]
            n=len(scores)
            ref=r["answer"]
            assert n in (3,4) and 0<=ref<n
            avg=aligned(scores)
            a=int(np.argmax(scores[0])==ref)
            b=int(np.argmax(avg)==ref)
            ties+=int((avg==avg.max()).sum()>1)
            first+=a
            mean+=b
            total+=sum(int((np.argmax(row)+i)%n==ref) for i,row in enumerate(scores))
            changes.append((b-a,1))
        out[k]=dict(n=len(data),first=first,rotated=total,aligned=mean,ties=ties,
                    gain=changes.count((1,1)),loss=changes.count((-1,1)),**compare(changes))
    return out


def audit(write):
    from .sealed_results import load,save_rows
    dev=[dict(answer=r["answer"],scores=[{k:t["values"][k]["scores"] for k in MODES}
               for t in r["rows"]]) for r in load("video")]
    if write:
        save_rows(PUBLIC/"count.jsonl",[read(OUT/"count"/f"{i:03}.json") for i,_ in sources()])
        (PUBLIC/"count.json").write_bytes((OUT/"count"/"design.json").read_bytes())
    rows=load("count")
    assert len(rows)==len({r["sha"] for r in rows})==len({r["source"] for r in rows})==192
    assert all(len(r["scores"])==4 for r in rows)
    other={json.loads(s)["sha"] for s in Path("examples/directions/rows.jsonl").read_bytes().splitlines()}
    assert not other.intersection(r["sha"] for r in rows)
    assert read(PUBLIC/"count.json")["code"]==digest(Path(__file__).read_bytes().replace(b"\r\n",b"\n"))
    result=dict(dev=summarize(dev),check=summarize(rows))
    path=PUBLIC/"position.json"
    if write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    assert result==read(path)
    print(result)


if __name__=="__main__":
    import sys
    if "--fetch" in sys.argv:
        fetch()
    elif "--run" in sys.argv:
        run()
    else:
        audit("--build" in sys.argv)
