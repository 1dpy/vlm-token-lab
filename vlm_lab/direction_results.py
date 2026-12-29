"""Audit numeric motion evidence without relying on the local media or model."""
import hashlib
import json
import re
from collections import defaultdict
from .direction_data import PUBLIC,OUT,records
from .direction_study import jobs,load,previous
from .movement import INVERSE,estimate,anchors
from .tracking import decide,patches,request,heading
from .moment_results import compare

# One key for each original video. Reverse clips use the opposite direction.
TARGET={4:5,15:7,37:11,56:7,90:8,106:9,136:11,152:5,164:5,178:11,210:6,295:11,
        309:5,360:5,468:5,491:5,497:5,515:11,668:5,1370:7,1394:13,1454:10}


def baseline_code(text):
    """Strict five-way evaluation. A cardinal direction is not a diagonal."""
    text=re.sub(r"\s+","",text).replace("方","").replace("上角","上").replace("下角","下")
    if re.search("无法|不确定|不清楚|或|难以|看不出|不明",text):
        return -1
    if re.search("静止|静态|没有(?:发生|明显|任何|在|继续|进行|出现|明显的)*[移运变动]|没动|不动|未(?:发生|见|有)?[移运动]|保持原位|保持不变|未见变化|不移动|不运动",text):
        return 0
    end=re.split(r"往|朝|向|移到|到|至",text)[-1]
    for k,p in enumerate(("右上|上右","右下|下右","左下|下左","左上|上左","右","下","左","上"),1):
        if re.search(p,end):
            return k
    return -1


def build():
    import numpy as np
    from .flow import tracks
    from .movement import resolve
    labels={r["video"]:r["target"] for r in records()}
    output=[]
    for r in jobs():
        frames,times,indices,sha=load(r)
        v=resolve(frames,r["q"],initial=True)
        source=int(r["code"].strip("sr"))
        if r["split"]=="natural":
            target=TARGET[source]
            if r["code"].endswith("r"):
                target=INVERSE[target]
            obs=tracks(frames).round(7).tolist()
        else:
            target=labels[r["video"]]
            spec=request(r["q"])
            obs=[patches(f,*spec) for f in frames]
        row=dict(code=r["code"],split=r["split"],source=source,target=target,sha=sha,
                 indices=indices,obs=obs)
        replay(row,r["q"])
        assert row["vote"]==(v["value"] if v else -1)
        output.append(row)
    return output


def replay(r,q):
    import numpy as np
    obs=r["obs"]
    r.update(vote=-1,raw=-1,ends=-1,method="fallback")
    if r["split"]=="natural":
        v=estimate(np.asarray(obs),q,len(r["indices"])-1)
        if v:
            r.update(vote=v[0],method=v[1])
        if "sample" in r:
            from .movement import camera_stable
            from .subject_track import movement
            r.update(final=r["vote"],route=r["method"])
            if r["method"]=="camera" and not camera_stable(obs):
                r.update(final=-1,route="fallback")
            item=movement(r["sample"],q)
            if item:
                r.update(final=item["value"],route="object",anchors=item["points"])
        return
    assert len(obs)==len(r["indices"])
    if obs[0] and obs[-1]:
        a,b=obs[0][0],obs[-1][0]
        r["ends"]=heading(b[0]-a[0],b[1]-a[1],(a[2]*a[3]*b[2]*b[3])**.25)
    result=decide(obs)
    if result:
        r["raw"]=result["value"]
        if result["use"]:
            r.update(vote=result["value"],method="target")
            r["anchors"]=anchors(result["track"])


def stress():
    """Re-run tracking on reflected pixels. No duplicate clips enter the test denominator."""
    from PIL import ImageOps
    from .tracking import track
    rows=previous(OUT/"obs.jsonl")
    for r,job in zip(rows[:200],jobs()[:200],strict=True):
        frames=load(job)[0]
        assert r["code"]==job["code"]
        mirror=track([ImageOps.mirror(f) for f in frames],job["q"])
        backward=decide(r["obs"][::-1])
        r["mirror"]=mirror["value"] if mirror and mirror["use"] else -1
        r["reverse"]=backward["value"] if backward and backward["use"] else -1
    write(OUT/"obs.jsonl",rows)


def join(rows,natural_scores):
    answers=previous(OUT/"baseline.jsonl")
    from .subject_track import subject
    samples={r["code"]:r["sample"] for r in previous(OUT/"subjects.jsonl")}
    for r,a in zip(rows,answers,strict=True):
        assert r["code"]==a["code"] and r["sha"]==a["sha"] and r["indices"]==a["indices"]
        if r["split"]=="natural":
            r["sample"]=samples[r["code"]] if subject(a["q"]) else []
            replay(r,a["q"])
        base=natural_scores[a["code"]] if r["split"]=="natural" else baseline_code(a["text"])
        r.update(base=base,digest=hashlib.sha256(a["text"].encode("utf8")).hexdigest(),visual=a["visual"])


def correct(r,value):
    # A left/right reference only constrains the horizontal component, and likewise for up/down.
    axes={1:(5,8),2:(5,6),3:(7,6),4:(7,8)}
    return value==r["target"] or (r["split"]=="natural" and r["target"] in axes.get(value,()))


def stats(rows):
    def score(r,k):
        v=r[k]
        return int(correct(r,v if v>=0 else r["base"]))
    names=("base","vote","raw","ends")
    result={k:sum(score(r,k) for r in rows) for k in names}
    result.update(n=len(rows),read=sum(r["vote"]>=0 for r in rows),
                  direct=sum(correct(r,r["vote"]) for r in rows))
    groups=defaultdict(list)
    for r in rows:
        groups[r["source"]].append(score(r,"vote")-score(r,"base"))
    diff=[d for g in groups.values() for d in g]
    result.update(sources=len(groups),gain=diff.count(1),loss=diff.count(-1),
                  **compare([(sum(g),len(g)) for g in groups.values()]))
    if rows[0]["split"]=="natural":
        result["strict"]={k:sum((r[k] if r[k]>=0 else r["base"])==r["target"] for r in rows)
                          for k in ("base","vote")}
        pairs=[[r for r in rows if r["source"]==i] for i,g in groups.items() if len(g)==2]
        result.update(pairs=len(pairs),both={k:sum(all(score(r,k) for r in pair) for pair in pairs)
                                              for k in ("base","vote")})
        result.pop("raw")
        result.pop("ends")
    else:
        partial={1:(5,8),2:(5,6),3:(7,6),4:(7,8),0:()}
        result["lenient"]={k:sum(score(r,k) or
            (r[k] if r[k]>=0 else r["base"]) in partial[r["target"]] for r in rows)
            for k in ("base","vote")}
        for key,permutation in [("mirror",(0,4,3,2,1,7,6,5,8)),("reverse",INVERSE)]:
            selected=[r for r in rows if r["vote"]>=0 and r[key]>=0]
            result[key]=dict(comparable=len(selected),consistent=sum(
                permutation[r["vote"]]==r[key] for r in selected))
    return result


def audit(rows):
    from .direction_study import MORE
    questions=dict(line.split(" ",1) for line in MORE.splitlines())
    assert len({r["sha"] for r in rows})==len({r["code"] for r in rows})==len(rows)==241
    assert [r["split"] for r in rows]==["dev"]*40+["test"]*160+["natural"]*41
    for r in rows:
        assert 0<=r["target"]<14 and -1<=r["base"]<14
        q=questions[str(r["source"])] if r["split"]=="natural" else ""
        copy=dict(r)
        copy.pop("anchors",None)
        replay(copy,q)
        assert copy==r
    dev,test,natural=rows[:40],rows[40:200],rows[200:]
    return dict(dev=stats(dev),test=stats(test),natural=stats(natural),
                revised=stats([dict(r,vote=r["final"]) for r in natural]),
                stationary=stats([r for r in test if not r["target"]]),
                moving=stats([r for r in test if r["target"]]))


def write(path,rows):
    path.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows),encoding="utf8")


if __name__=="__main__":
    import sys
    if "--observe" in sys.argv:
        write(OUT/"obs.jsonl",build())
    elif "--stress" in sys.argv:
        stress()
    elif "--build" in sys.argv:
        data=previous(OUT/"obs.jsonl")
        join(data,json.loads((OUT/"labels.json").read_bytes()))
        result=audit(data)
        PUBLIC.mkdir(parents=True,exist_ok=True)
        write(PUBLIC/"rows.jsonl",data)
        (PUBLIC/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        result=audit(previous(PUBLIC/"rows.jsonl"))
        assert result==json.loads((PUBLIC/"summary.json").read_bytes())
        print(result)
