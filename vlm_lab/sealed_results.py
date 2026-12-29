"""Offline audit of locked GQA and MVBench controls. No media or engines required."""
from pathlib import Path
import json
import numpy as np
from .sealed import N,OUT,PUBLIC,METHODS,read,prior,digest,ROOT,SETS
from .moment_results import compare
from .sealed_video import MODES,HASH


def paired(a,b):
    diff=np.asarray(b,dtype=int)-np.asarray(a,dtype=int)
    return dict(gain=int((diff>0).sum()),loss=int((diff<0).sum()),
                **compare([(int(x.sum()),len(x)) for x in diff]))


def image_stats(data):
    assert len(data)==len({r["image"] for r in data})==len({r["sha256"] for r in data})==N
    assert len({q["qid"] for r in data for q in r["rows"]})==2*N
    for r in data:
        assert len(r["rows"])==2
        for q in r["rows"]:
            v=q["values"]
            assert set(v)==set(METHODS)
            assert len({v[m]["positions"] for m in ("early","drop","late")})==1
            assert (v["full"]["count"],v["k144"]["count"],v["k288"]["count"])==(576,144,288)
            assert all(a["hit"] in (0,1) and a["ttft"]>0 and a["mib"]>0 for a in v.values())
            assert 64<=v["late"]["count"]<=320 and v["late"]["count"]==v["drop"]["count"]==v["early"]["count"]
    def matrix(k):
        return [[q["values"][k]["hit"] for q in r["rows"]] for r in data]
    result={}
    for k in METHODS:
        m=matrix(k)
        vals=[q["values"][k] for r in data for q in r["rows"]]
        result[k]=dict(hits=sum(map(sum,m)),both=sum(map(all,m)),count=round(float(np.mean([x["count"] for x in vals])),3),
                       ttft=round(float(np.median([x["ttft"] for x in vals])),2),
                       mib=max(x["mib"] for x in vals),vs_full=paired(matrix("full"),m))
    result["late_vs_early"]=paired(matrix("early"),matrix("late"))
    result["late_vs_drop"]=paired(matrix("drop"),matrix("late"))
    result["different_sequences"]=sum(q["values"]["drop"]["ids"]!=q["values"]["late"]["ids"]
                                      for r in data for q in r["rows"])
    return result


def video_stats(data):
    assert len(data)==len({r["sha"] for r in data})==200
    assert [r["source"] for r in data]==list(range(200))
    for r in data:
        assert r["answer"] in range(3)
        assert [q["shift"] for q in r["rows"]]==[0,1,2]
        for q in r["rows"]:
            assert set(q["values"])==set(MODES)
            for k,v in q["values"].items():
                assert v["k"]==(int(k[1:]) if k.startswith("k") else 512 if k=="full" else 176)
                assert len(v["scores"])==3 and np.isfinite(v["scores"]).all()
                assert v["pred"]==np.argmax(v["scores"])
    def matrix(k):
        return [[int((q["values"][k]["pred"]+q["shift"])%3==r["answer"]) for q in r["rows"]] for r in data]
    result={}
    for k in MODES:
        m=matrix(k)
        stable=sum(len({(q["values"][k]["pred"]+q["shift"])%3 for q in r["rows"]})==1 for r in data)
        result[k]=dict(original=sum(v[0] for v in m),rotated=sum(map(sum,m)),all_correct=sum(map(all,m)),
                       stable=stable,vs_full=paired(matrix("full"),m),
                       picks=[sum(q["values"][k]["pred"]==j for r in data for q in r["rows"]) for j in range(3)])
    result["k176_vs_drop"]=paired(matrix("drop"),matrix("k176"))
    result["k176_vs_merge"]=paired(matrix("merge"),matrix("k176"))
    result["k176_vs_uniform"]=paired(matrix("uniform"),matrix("k176"))
    result["labels"]=[sum(r["answer"]==j for r in data) for j in range(3)]
    result["without_short"]={k:dict(original=sum(t[0] for j,t in enumerate(matrix(k)) if j!=148),
                                    rotated=sum(sum(t) for j,t in enumerate(matrix(k)) if j!=148)) for k in MODES}
    return result


def save_rows(path,rows):
    path.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows),encoding="utf8")


def census():
    prior()
    prior_groups={}
    trace=[]
    for group in SETS:
        for row in read(ROOT/(group+".json")):
            key=row["image"]
            split=row.get("split",group)
            if key in prior_groups:
                assert group=="attribute/queries" and split=="dev"
            trace.append([key,row["sha256"],group,split])
            prior_groups[key]=group
    return trace


def overlap():
    from .direction_study import natural
    from .temporal_data import checksums,sources
    from .zh_cases import tasks
    from .get_moments import ROOT as MOMENTS
    from zipfile import ZipFile
    import av
    from io import BytesIO
    codes={r["source"] for r in natural()}
    pool=checksums()
    by={k:len(codes&{r["source"] for r in sources(k)}) for k in ("dev","revisit","fresh")}
    by["previous_chinese"]=len(codes&{r["source"] for r in tasks()+tasks(True)})
    by["natural_sources"]=len(codes)
    from .sealed_video import ROOT as STORE,ARCH,META
    with ZipFile(STORE/ARCH) as z:
        counts=[]
        for j,r in enumerate(read(STORE/META)):
            blob=z.read("ssv2_video/"+r["video"])
            assert digest(blob)==read(OUT/"video"/f"{j:03}.json")["sha"]
            assert digest(blob) not in pool.values()
            with av.open(BytesIO(blob)) as movie:
                counts.append(sum(1 for _ in movie.decode(video=0)))
    assert [(i,n) for i,n in enumerate(counts) if n<8]==[(148,5)]
    return dict(natural=by,frames=counts,tempcompass=list(sorted(set(pool.values()))))


def check(past,images,clips):
    assert len(past)==970 and len({v[0] for v in past})==952
    seen={}
    for key,sha,name,split in past:
        if key in seen:
            assert seen[key]==sha and name=="attribute/queries" and split=="dev"
        seen[key]=sha
    assert not set(seen).intersection(r["image"] for r in images)
    assert not set(seen.values()).intersection(r["sha256"] for r in images)
    other={json.loads(s)["sha"] for s in Path("examples/directions/rows.jsonl").read_bytes().splitlines()}
    assert not other.intersection(r["sha"] for r in clips)
    return dict(images=image_stats(images),video=video_stats(clips),previous_sources=len(seen),
                previous_hashes=len(set(seen.values())),reused_for_development=len(past)-len(seen))


def load(name):
    return [json.loads(line) for line in (PUBLIC/(name+".jsonl")).read_bytes().splitlines()]


def main(write=False):
    if write:
        PUBLIC.mkdir(exist_ok=True,parents=True)
        parts=[census(),[read(OUT/f"{i:03}.json") for i in range(N)],
               [read(OUT/"video"/f"{i:03}.json") for i in range(200)]]
        result=check(*parts)
        (PUBLIC/"overlap.json").write_text(json.dumps(overlap(),indent=2)+"\n",encoding="utf8")
        for name,rows in zip(("prior","image","video"),parts):
            save_rows(PUBLIC/(name+".jsonl"),rows)
        for k,path in [("image",OUT),("video",OUT/"video")]:
            (PUBLIC/(k+".json")).write_bytes((path/"design.json").read_bytes())
        (PUBLIC/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    result=check(load("prior"),load("image"),load("video"))
    extra=read(PUBLIC/"overlap.json")
    assert len(extra["frames"])==200 and [(i,n) for i,n in enumerate(extra["frames"]) if n<8]==[(148,5)]
    assert not set(extra["tempcompass"]).intersection(t["sha"] for t in load("video"))
    assert sum(extra["natural"][k] for k in ("dev","revisit","fresh"))==extra["natural"]["natural_sources"]==22
    for k in ("image","video"):
        meta=read(PUBLIC/(k+".json"))
        if k=="video":
            assert meta["hashes"]==HASH
        for name,value in meta["code"].items():
            assert digest(Path(__file__).with_name(name+".py").read_bytes().replace(b"\r\n",b"\n"))==value,name
    assert result==read(PUBLIC/"summary.json")
    print("Verified 48 image pairs, 200 videos and all rotated choices.")


if __name__=="__main__":
    import sys
    main("--build" in sys.argv)
