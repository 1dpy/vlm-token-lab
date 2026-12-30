"""Build matched visual pairs from locked Perception Test validation annotations."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,crc32
import argparse
import json
import re
import numpy as np

from .change_data import META,ROOT as META_ROOT,Videos,sources,BASE
from .r29_data import id27,id28,key as id29,load,lines,check,dump,history as past
from .state_data import FILE
from .get_video import get
from .gqa import member

ROOT=Path("data/r30")
OUT=Path("runs/r30")
PUBLIC=Path("examples/counterfactual")
GROUPS=("move","side","natural")
N={"dev":12,"confirm":72}
TARGETS=set("person bottle book box cup ball chair glass bowl plate bag pillow paper jar toy shoe door kettle apple banana remote-control laptop spoon".split())
NATURAL={
 "dev":("Which statement describes better the actions done by the person?",
        "Which of the following describes better the actions done"),
 "confirm":("Where is the person?","Can the person close the door during the last attempt?",
            "Is the paper lined or plain?","Can the box be closed at the end?",
            "Is the number of written letters equal","Is the electric device connected")}
CLOCK=list(range(8))


def key(name):
    return sha256(("r30/v1/"+name).encode()).hexdigest()


def stem_id(text):
    return id29("stem/"+" ".join(text.lower().split()))


def history():
    h,s=past()
    for part in load(Path("examples/correctness/plan.json"))["inputs"].values():
        for _,a,b,_ in part:
            h.add(a)
            s.add(b)
    check(len(h)==3698,"Incomplete history")
    return h,s


def annotations():
    for path,h in META.items():
        get((BASE+path,META_ROOT/Path(path).name,h))
    cut=load(META_ROOT/"cut_frame_mapping_valid.json")
    skip={name for _,name,_,_ in sources()}|{Path(r["video"]).stem for r in load(FILE)}
    a=set(load(Path("examples/adaptive/plan.json"))["sources"])
    b={v[0] for v in load(Path("examples/retention/plan.json"))["video"]["inputs"]}
    c={v[0] for rows in load(Path("examples/correctness/plan.json"))["inputs"].values() for v in rows}
    with ZipFile(META_ROOT/"valid_annotations.zip") as z:
        parts=re.split(rb'"(video_\d+)": \{"metadata": ',z.read("all_valid.json"))
    pool={}
    decoder=json.JSONDecoder()
    for raw,p in zip(parts[1::2],parts[2::2]):
        n=raw.decode()
        if cut.get(n)!=-1 or n in skip or id27(n) in a or id28(n) in b or id29(n) in c:
            continue
        row=decoder.raw_decode('{"metadata": '+p.decode())[0]
        pool[n]={k:row.get(k,[]) for k in ("metadata","object_tracking","mc_question")}
    check(len(pool)==4538,"Changed candidate pool")
    return pool


def objects(row,task):
    d=row["metadata"]
    if task=="move" and d["is_camera_moving"]:
        return
    counts=Counter(x["label"] for x in row["object_tracking"])
    for obj in row["object_tracking"]:
        name=obj["label"]
        if counts[name]!=1 or name not in TARGETS:
            continue
        pts=[]
        for n,b,oc in zip(obj["frame_ids"],obj["bounding_boxes"],obj["is_masked"],strict=True):
            if oc or len(b)!=4:
                continue
            x,y,u,v=b
            w,h=u-x,v-y
            if min(x,y)<0 or max(u,v)>1 or w*h<.012 or min(w,h)<.065 or max(w,h)>.96:
                continue
            pts.append((n,(x+u)/2,b))
        if task=="side":
            if pts and pts[0][0]==0:
                _,x,b=pts[0]
                if (abs(x-.5)>=.20 and (b[2]-b[0])*(b[3]-b[1])>=.02
                        and (b[2]<.5 or b[0]>.5)):
                    yield abs(x-.5),name,[0,d["num_frames"]-1],[b],int(x>.5)
        else:
            for i,(t,x,b) in enumerate(pts):
                for z,u,c in pts[i+1:]:
                    if z-t>=30 and abs(u-x)>=.30 and max(abs(x-.5),abs(u-.5))>=.20:
                        yield abs(u-x),name,[t,z],[b,c],int(u>x)


def wording(group,phase,j,name):
    w=name.replace("-"," ")
    if group=="move":
        templates=["Which way does the {} shift horizontally between the first and last frames?",
                   "Comparing the last frame to the first, where has the {} moved horizontally?",
                   "What is the horizontal direction of the {}'s net movement across the clip?",
                   "From start to finish, which way does the center of the {} shift on screen?"]
        opts=["To the left","To the right","No horizontal shift"]
    else:
        templates=["Where is the {} horizontally in the first frame?",
                   "At the start of this video, which side of the screen contains the {}?",
                   "Looking at the first frame, where is the center of the {} on screen?",
                   "Which horizontal part of the first image shows the {}?"]
        opts=["Left side","Right side","Center"]
    return templates[0 if phase=="dev" else 1+j%3].format(w),opts


def natural(pool,used,phase):
    per=N[phase]//len(NATURAL[phase])
    out=[]
    for topic,phrase in enumerate(NATURAL[phase]):
        buckets=defaultdict(list)
        for n,row in pool.items():
            if n in used:
                continue
            for q in row["mc_question"]:
                if phrase not in q["question"] or len(set(q["options"]))!=3:
                    continue
                label=q["options"][q["answer_id"]]
                if "don't know" in label.lower():
                    continue
                buckets[q["question"],tuple(sorted(q["options"]))].append((n,label,q["id"]))
        count=0
        for stem,opts in sorted(buckets,key=lambda k:key(str(k))):
            candidates=sorted(buckets[stem,opts],key=lambda x:key("pair/"+x[0]))
            for i,(a,y,j) in enumerate(candidates):
                if a in used or count==per:
                    continue
                for b,z,k in candidates[i+1:]:
                    if b in used or b==a or y==z:
                        continue
                    out.append(dict(group="natural",names=[a,b],topic=topic,qids=[j,k],
                        spans=[[0,pool[n]["metadata"]["num_frames"]-1] for n in (a,b)],
                        question=stem,options=list(opts),labels=[opts.index(y),opts.index(z)]))
                    used.update([a,b])
                    count+=1
                    break
        check(count==per,"Insufficient paired sources for topic "+str(topic))
    return out


def select(pool):
    used=set()
    parts={k:natural(pool,used,k) for k in N}
    for group in GROUPS[:2]:
        for phase,n in N.items():
            counts=Counter()
            for name in sorted(pool,key=lambda v:key(group+"/"+v)):
                if name in used:
                    continue
                cap=3 if phase=="dev" else 9
                candidate=max((x for x in objects(pool[name],group) if counts[x[1]]<cap),default=None)
                if candidate is None:
                    continue
                _,noun,span,boxes,y=candidate
                stem,opts=wording(group,phase,sum(counts.values()),noun)
                parts[phase].append(dict(group=group,names=[name],spans=[span],noun=noun,boxes=boxes,
                    question=stem,options=opts,labels=[y,1-y]))
                used.add(name)
                counts[noun]+=1
                if sum(counts.values())==n:
                    break
            check(sum(counts.values())==n,"Not enough distinct targets")
    old=load(Path("examples/correctness/plan.json"))["inputs"]
    stems={d[0] for k in ("fit","dev") for row in old[k] for d in row[3]}
    for phase,rows in parts.items():
        for row in rows:
            check(stem_id(row["question"]) not in stems,"Repeated question stem")
            menu=row["options"]
            order=sorted(range(3),key=lambda i:key("order/"+row["names"][0]+"/"+str(i)))
            row["options"]=[menu[k] for k in order]
            row["labels"]=[order.index(y) for y in row["labels"]]
        stems.update(stem_id(row["question"]) for row in rows)
        rows.sort(key=lambda r:key("run/"+r["names"][0]))
    return parts


def bounds(span,count):
    check(0<=span[0]<span[1]<=count,"Unexpected media span")
    return [span[0],min(span[1],count-1)]


def sample(blob,span,return_span=False):
    import av
    from io import BytesIO
    with av.open(BytesIO(blob)) as container:
        stream=container.streams.video[0]
        stream.thread_count=2
        actual=bounds(span,stream.frames)
        ids=np.linspace(*actual,8).round().astype(int).tolist()
        check(0<=ids[0]<ids[-1]<stream.frames and len(set(ids))==8,"Bad frame bounds")
        factor=min(1.,448/max(stream.width,stream.height))
        w,h=[max(2,round(k*factor/2)*2) for k in (stream.width,stream.height)]
        images=[]
        for i,frame in enumerate(container.decode(stream)):
            if i in ids:
                images.append(frame.reformat(width=w,height=h,format="rgb24",interpolation="AREA").to_ndarray())
            if i==ids[-1]:
                break
    check(len(images)==8,"Missing sampled frames")
    return (np.stack(images),actual) if return_span else np.stack(images)


def change(x,group):
    if group=="move":
        return x[::-1].copy()
    if group=="side":
        return x[:,:,::-1].copy()
    raise ValueError(group)


def download(parts):
    folder=ROOT/"video"
    folder.mkdir(parents=True,exist_ok=True)
    jobs=[(n,span) for phase in N for r in parts[phase] for n,span in zip(r["names"],r["spans"],strict=True)]
    check(len(jobs)==len({n for n,_ in jobs})==336,"Missing or duplicate IDs")
    z=Videos()
    with ZipFile(z) as f:
        entries={Path(x.filename).stem:x for x in f.infolist() if x.filename.endswith(".mp4")}
    print("sources",len(jobs),"bytes",sum(entries[n].compress_size for n,_ in jobs),flush=True)
    def save(job):
        n,span=job
        info=entries[n]
        p=folder/(n+".mp4")
        blob=p.read_bytes() if p.exists() else member(z.url,info)
        check(len(blob)==info.file_size and crc32(blob)==info.CRC,"Bad media")
        h=sha256(blob).hexdigest()
        if not p.exists():
            tmp=p.with_suffix(".part")
            tmp.write_bytes(blob)
            tmp.replace(p)
        dest=p.with_suffix(".npz")
        if not dest.exists():
            tmp=p.with_suffix(".part.npz")
            np.savez(tmp,frames=sample(blob,span),sha=h,span=span)
            tmp.replace(dest)
        with np.load(dest,allow_pickle=False) as f:
            check(str(f["sha"])==h and f["span"].tolist()==span,"Stale frames")
            return h,sha256(f["frames"].tobytes()).hexdigest()
    files,frames=history()
    with ThreadPoolExecutor(10) as workers:
        for j,f in enumerate(as_completed([workers.submit(save,job) for job in jobs]),1):
            h,s=f.result()
            check(h not in files and s not in frames,"Duplicate media")
            files.add(h)
            frames.add(s)
            if j%12==0:
                print(j,"/",len(jobs),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--fetch",action="store_true")
    if p.parse_args().fetch:
        download(load(ROOT/"pairs.json"))
    else:
        parts=select(annotations())
        path=ROOT/"pairs.json"
        if path.exists():
            check(load(path)==parts,"Different selection")
        else:
            dump(path,parts)
        for k,v in parts.items():
            print(k,len(v),len({r["question"] for r in v}))


if __name__=="__main__":
    main()
