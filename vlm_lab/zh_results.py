"""Recompute the open-answer audit. Public records contain only IDs, counts and adjudications."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from .attribute_study import previous
from .moment_results import compare
from .story import route,category,policy,pick
from .zh_cases import tasks,questions,CHECK,FOLLOW
from .zh_cache import OUT,CACHE

PUBLIC=Path("examples/zh")
# 2 complete, 1 partially correct, 0 incorrect / misses the requested fact.
LEVELS=(0,1,2)
METHODS=("base","strip","motion","control","combined")


def fingerprint(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def flatten(v,variant):
    for part in ("first","second"):
        if part not in v:
            continue
        ans=v[part]
        follow=part=="second"
        question=v["follow"] if follow else v["q"]
        code=str(v["key"])+("s" if follow else "")
        yield dict(code=code,source=v["source"],split=v["split"],group="scene" if follow else v["group"],
                   question=question,variant=variant,kind=v["input"],indices=v["indices"],visual=v["visual"],
                   video_sha=v["sha"],
                   **ans,sha=fingerprint(ans["text"]))


def local(variant):
    return [r for v in previous(OUT/(variant+".jsonl")) for r in flatten(v,variant)]


def references():
    path=OUT/"refs.json"
    if path.is_file():
        return json.loads(path.read_bytes())
    import pyarrow.parquet as pq
    rows=pq.read_table("data/tempcompass/test-00000-of-00001.parquet",columns=["answer"]).to_pylist()
    return {**{str(i):rows[i]["answer"] for i in questions()},
            **{str(k)+"s":"对照原片核对场景" for k in FOLLOW}}


def review():
    # Present different answers to the same question once each in hash order.
    refs=references()
    bank={}
    for name in METHODS:
        for v in local(name):
            bank[v["code"],v["sha"]]=v
    rows=[]
    for (key,sha),v in sorted(bank.items(),key=lambda t:hashlib.sha256((t[0][0]+t[0][1]).encode()).digest()):
        rows.append(dict(code=key,question=v["question"],ref=refs[key],text=v["text"],sha=sha))
    return rows


def build():
    import numpy as np
    reviews=previous(OUT/"review.jsonl")
    grades={(t["code"],t["sha"]):t["grade"] for t in reviews}
    assert len(grades)==len(reviews)
    registry={str(t["key"]):t for t in tasks()+tasks(True)}
    result=[]
    for name in METHODS:
        for v in local(name):
            target=registry[v["code"].removesuffix("s")]
            assert v["question"]==target["follow" if v["code"].endswith("s") else "q"]
            assert v["source"]==target["source"] and v["split"]==target["split"]
            assert v["group"]==("scene" if v["code"].endswith("s") else target["group"])
            with np.load(CACHE/(v["source"]+".npz"),allow_pickle=False) as frames:
                assert v["indices"]==frames["indices"].tolist() and v["video_sha"]==str(frames["sha"])
                v["times"]=frames["times"].tolist()
            v["used_indices"]=[v["indices"][j] for j in pick(v["times"])] if v["kind"]=="image" else v["indices"]
            v["query_sha"]=fingerprint(v["question"])
            grade=grades[v["code"],v["sha"]]
            result.append(dict(grade=grade,**{k:t for k,t in v.items() if k not in ("text","question")}))
    return result


def tally(rows):
    counts=Counter(r["grade"] for r in rows)
    return dict(n=len(rows),complete=counts[2],partial=counts[1],miss=counts[0],
                limit=sum(r["limited"] for r in rows),mean_tokens=round(sum(r["tokens"] for r in rows)/len(rows),2))


def delta(pairs):
    diff=[int(b["grade"]==2)-int(a["grade"]==2) for a,b in pairs]
    return dict(n=len(pairs),gain=diff.count(1),loss=diff.count(-1),
                **compare([(v,1) for v in diff]))


def check_review(records,reviewer):
    """Compare an optional second review, counting duplicate answers just once."""
    initial={(r["code"],r["sha"]):r["grade"] for r in records}
    second={}
    for row in reviewer:
        k=row["code"],row["sha"]
        if k not in initial or k in second or type(row["grade"]) is not int or row["grade"] not in LEVELS:
            raise ValueError("Unknown answer, duplicate or invalid grade")
        second[k]=row["grade"]
    if not second:
        raise ValueError("No ratings to compare")
    return dict(distinct=len(initial),reviewed=len(second),
                exact=sum(g==initial[k] for k,g in second.items()),
                same_complete=sum((g==2)==(initial[k]==2) for k,g in second.items()),
                differences=[dict(code=k[0],sha=k[1],first=initial[k],second=g)
                             for k,g in second.items() if g!=initial[k]])


def audit(records):
    by={}
    grades={}
    prompts=questions()
    for row in records:
        key=row["code"],row["variant"]
        assert key not in by and row["grade"] in LEVELS
        assert row["indices"]==sorted(set(row["indices"])) and 4<=len(row["indices"])<=16
        assert len(row["indices"])==len(row["times"]) and len(row["indices"])%2==0
        ids=pick(row["times"]) if row["kind"]=="image" else range(len(row["times"]))
        assert [row["indices"][j] for j in ids]==row["used_indices"]
        key_id=int(row["code"].removesuffix("s"))
        assert row["query_sha"]==fingerprint((FOLLOW if row["code"].endswith("s") else prompts)[key_id])
        assert 0<=row["tokens"]<=48 and len(row["sha"])==64
        assert grades.setdefault((row["code"],row["sha"]),row["grade"])==row["grade"]
        by[key]=row
    table,extra,scene=[],[],[]
    sources=set()
    files=set()
    added={int(line.split()[0]) for line in CHECK.splitlines()}
    for index,q in prompts.items():
        k=str(index)
        check=index in added
        base=by.pop((k,"control" if check else "base"))
        assert base["source"] not in sources and base["kind"]=="video"
        sources.add(base["source"])
        assert base["video_sha"] not in files
        files.add(base["video_sha"])
        assert base["split"] in (("check",) if check else ("dev","test"))
        row=dict(base=base,category=category(q))
        for method in (("combined",) if check else ("strip","motion")):
            expected=policy(q) if check else method
            v=by.pop((k,method)) if check or route(q,method) else base
            assert all(base[f]==v[f] for f in ("source","split","group","indices","times","video_sha"))
            assert v["kind"]==("image" if v is not base and expected=="strip" else "video")
            row[method]=v
        if not check:
            row["combined"]=row[policy(q)]
        (extra if check else table).append(row)
        if index in FOLLOW:
            follow=by.pop((k+"s","base"))
            assert all(follow[f]==base[f] for f in ("source","split","kind","indices","times","video_sha"))
            assert follow["group"]=="scene"
            scene.append(follow)
    assert len(table)==100 and len(scene)==25 and len(extra)==36 and not by
    assert len(records)==299 and Counter(v["base"]["split"] for v in table)==dict(dev=23,test=77)
    assert Counter(v["base"]["group"] for v in table)==dict(action=48,order=16,attribute_change=16,direction=20)
    assert Counter(v["base"]["group"] for v in extra)==dict(order=1,attribute_change=19,direction=16)
    def stats(items):
        a=[v["base"] for v in items]
        result=dict(base=tally(a))
        for name in ("strip","motion","combined"):
            if name in items[0]:
                b=[v[name] for v in items]
                result[name]=tally(b)
                result[name+"_vs_base"]=delta(list(zip(a,b,strict=True)))
        return result
    def groups(items):
        return {k:stats([t for t in items if t["base"]["group"]==k])
                for k in sorted({v["base"]["group"] for v in items})}
    return dict(primary=stats(table),followup=tally(scene),groups=groups(table),
                split={s:stats([t for t in table if t["base"]["split"]==s]) for s in ("dev","test")},
                routed={k:stats([t for t in table if t["category"]==k]) for k in ("order","change","direction")},
                check=stats(extra),check_groups=groups(extra),generated=len(records))


if __name__=="__main__":
    import sys
    if "--review" in sys.argv:
        rows=review()
        (OUT/"blind.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
        print(len(rows),"responses for semantic review")
    else:
        dest=PUBLIC/"scores.jsonl"
        path=PUBLIC/"summary.json"
        if "--build" in sys.argv:
            rows=build()
            stats=audit(rows)
            PUBLIC.mkdir(parents=True,exist_ok=True)
            dest.write_text("".join(json.dumps(t,separators=(",",":"))+"\n" for t in rows),encoding="utf8")
            path.write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
        records=previous(dest)
        result=audit(records)
        assert result==json.loads(path.read_bytes())
        if "--reviewer" in sys.argv:
            other=previous(Path(sys.argv[sys.argv.index("--reviewer")+1]))
            print(json.dumps(check_review(records,other),indent=2))
        else:
            print(result["primary"],result["followup"],result["check"])
