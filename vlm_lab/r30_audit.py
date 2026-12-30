"""Identity, provenance, sampling and label checks before inference."""
from hashlib import sha256
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from .r28_audit import distances,signature
from .r30_data import ROOT,OUT,N,GROUPS,key,stem_id,load,lines,check,dump,history,change,sample
from .temporal_data import fingerprint

MANIFEST="adae67033ce632861f5d1754ac39e29b1215a31f8825b83407673b86afa4accc"


def records():
    check(fingerprint(ROOT/"pairs.json")==MANIFEST,"Changed pair definitions")
    return load(ROOT/"pairs.json")


def historical():
    expected=history()[1]
    sig=[]
    for d in ("runs/changes/new","data/r27/video","data/r28/video","data/r28/objects","data/r29/video"):
        for p in sorted(Path(d).glob("*.npz")):
            sig.append(signature(p,expected))
    check(len(sig)==1296,"Missing earlier frame caches")
    return sig


def digest(x):
    return sha256(x.tobytes()).hexdigest()


def confirm_geometry(row):
    g=row["group"]
    y,z=row["labels"]
    opts=row["options"]
    check(0<=y<3 and 0<=z<3 and y!=z and len(set(opts))==len(opts)==3,"Not opposing answers")
    check(len(set(row["names"]))==len(row["names"])==(2 if g=="natural" else 1),"Bad pair")
    if g=="natural":
        return []
    boxes=np.asarray(row["boxes"])
    cx=(boxes[:,0]+boxes[:,2])/2
    if g=="move":
        check(len(cx)==2 and abs(cx[0]-cx[1])>=.30,"Displacement")
        target="To the right" if cx[1]>cx[0] else "To the left"
        other="To the left" if cx[1]>cx[0] else "To the right"
    elif g=="side":
        check(len(cx)==1 and abs(cx[0]-.5)>=.2 and (boxes[0,0]>.5 or boxes[0,2]<.5),"Center")
        target="Right side" if cx[0]>.5 else "Left side"
        other="Left side" if cx[0]>.5 else "Right side"
    else:
        raise ValueError("Unknown pair type")
    check([opts[y],opts[z]]==[target,other],"Reversed label map")
    return cx.round(6).tolist()


def frames(row,redecode=False,adjustments=None):
    arrays=[]
    sources=[]
    for n,span in zip(row["names"],row["spans"],strict=True):
        p=ROOT/"video"/n
        with np.load(p.with_suffix(".npz"),allow_pickle=False) as f:
            x,h=f["frames"],str(f["sha"])
            check(f["span"].tolist()==span and x.ndim==4 and x.shape[0]==8 and x.dtype==np.uint8
                  and x.shape[3]==3 and len(set(np.linspace(*span,8).round()))==8,"Frame metadata")
        if redecode:
            data=p.with_suffix(".mp4").read_bytes()
            decoded,actual=sample(data,span,True)
            check(sha256(data).hexdigest()==h and np.array_equal(decoded,x),"Decode mismatch")
            if actual!=span and adjustments is not None:
                adjustments.append(key(n))
        arrays.append(x)
        sources.append([key(n),h,digest(x)])
    if len(arrays)==1:
        x=arrays[0]
        y=change(x,row["group"])
        check(np.array_equal(change(y,row["group"]),x),"Non-involutive transform")
        arrays.append(y)
    check(digest(arrays[0])!=digest(arrays[1]),"Identical pair")
    return arrays,sources


def describe(row,arrays,sources):
    return dict(group=GROUPS.index(row["group"]),sources=sources,second=digest(arrays[1]),
                labels=row["labels"],centers=confirm_geometry(row),stem=stem_id(row["question"]),
                prompt=key(str([row["question"],row["options"]])),topic=row.get("topic",-1),
                target=key(row.get("noun","natural")))


def audit(phase):
    rows=records()[phase]
    from concurrent.futures import ThreadPoolExecutor
    files,images=history()
    prior=load(OUT/"historical.json")
    prior=[int(h,16) for h in prior]
    old=[]
    if phase=="confirm":
        for r in load(OUT/"dev_inputs.json")["rows"]:
            for _,a,b in r["sources"]:
                files.add(a)
                images.add(b)
        old=[int(h,16) for h in load(OUT/"dev_local.json")]
    def read(row):
        corrections=[]
        arrays,sources=frames(row,True,corrections)
        sig=[signature(ROOT/"video"/(n+".npz"),{s[2]}) for n,s in zip(row["names"],sources,strict=True)]
        return describe(row,arrays,sources),sig,corrections
    sigs=[]
    inputs=[]
    adjustments=[]
    with ThreadPoolExecutor(4) as pool:
        for r,sig,corrections in pool.map(read,rows):
            adjustments+=corrections
            for uid,h,f in r["sources"]:
                check(h not in files and f not in images,"Overlap across data")
                files.add(h)
                images.add(f)
            sigs+=sig
            inputs.append(r)
    screen=dict(internal=distances(sigs),historical=distances(sigs,prior))
    if old:
        screen["development"]=distances(sigs,old)
    print(phase,len(inputs),len(sigs),screen,flush=True)
    check(not any(v["at_most_25"] for v in screen.values()),"Investigate near copies")
    dump(OUT/(phase+"_local.json"),[format(s,"0128x") for s in sigs])
    dump(OUT/(phase+"_inputs.json"),dict(rows=inputs,screen=screen,adjustments=adjustments))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["history",*N])
    phase=p.parse_args().phase
    if phase=="history":
        sigs=historical()
        dump(OUT/"historical.json",[format(s,"0128x") for s in sigs])
        print("Historical frame caches",len(sigs))
    else:
        audit(phase)
