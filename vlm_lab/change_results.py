"""Numerical audit of R26: verify the probe, source separation, decisions and error tradeoffs."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

from .bridge_results import load,save,check,file_hash
from .change_data import META,OUT,PUBLIC,GROUPS,SIZE
from .change_train import train
from .change_gate import decide
from .semantic import compare

NAMES = ("change_data","change_frames","change_gate","change_train","change_track","change_study")
METHODS = ("full","four","legacy","peak","proposal","no_track","guarded")
TIMED = ("four","semantic","guarded")
SEED = 2601


def text_hash(p):
    return sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def history():
    base = load(Path("examples/bridge/design.json"))
    old = set(base["prior"])|{r[2] for r in base["sources"]}
    for name in ("semantic","semantic/state"):
        rows = [json.loads(s) for s in Path("examples",name,"scores.jsonl").read_bytes().splitlines()]
        old.update(r["sha"] for r in rows)
    return old,rows


def validate(policy,records):
    old,prior = history()
    check(len(old)==2402 and len(records)==256,"Study size")
    check(policy["dataset"]==META and policy["changes"]=={k:file_hash(k) for k in NAMES},
          "Changed study code or metadata")
    check(policy["train"]==text_hash(PUBLIC/"train.json") and
          policy["plan"]==text_hash(Path("docs/26-protocol.md")),"Changed plan or training sample")
    older = load(Path("examples/semantic/policy.json"))
    check({k:policy[k] for k in older}==older,"Changed model or R24 reference")
    dev = load(PUBLIC/"train.json")
    check(len(dev)==len({r["sha"] for r in dev})==128 and
          all(r["sha"]==prior[r["idx"]]["sha"] for r in dev),"Unexpected development split")
    head = train(dev)
    check((head["light"]["n"],head["device"]["n"])==(67,61),"Probe sizes")
    frames = set()
    total = 0
    for i,r in enumerate(records):
        check(r["index"]==i and r["group"]==GROUPS[i//SIZE],"Study order")
        check(r["sha"] not in old and r["frames"] not in frames and len(bytes.fromhex(r["sha"]))==32
              and len(bytes.fromhex(r["frames"]))==32,"Duplicate source or frame set")
        old.add(r["sha"])
        frames.add(r["frames"])
        items = r["answers"]
        check(1<=len(items)<=3 and len(set(q["qid"] for q in items))==len(items),"Question count")
        check(len(r["times"])==8 and min(np.diff(r["times"]))>0,"Bad timestamps")
        for q in items:
            total += 1
            s = q["scores"]
            check(type(q["label"]) is int and q["label"] in range(3) and set(s)==set(METHODS)
                  and all(np.shape(v)==(3,) and np.isfinite(v).all() for v in s.values()),"Scores")
            raw = compare(q["legacy"],r["times"],r["anchors"],s["four"])[0]
            result = decide(q["rule"],s["four"],q["evidence"],head)
            check(result["reason"]==q["reason"],"Gate decision")
            no_track = s["four"] if q["rule"]["path"] in ("device","light") else result["final"]
            for key,values in (("legacy",raw["fused"]),("peak",raw["best"]),("guarded",result["final"]),
                               ("proposal",result["proposal"]),("no_track",no_track)):
                check(np.allclose(s[key],values,atol=1.e-8,rtol=0),"Score mismatch "+key)
    check(total==379,"Incomplete answers")
    return {k:{f:v for f,v in row.items() if f!="model"} for k,row in head.items()}


def answers(rows):
    return [q for r in rows for q in r["answers"]]


def evaluate(rows):
    items = answers(rows)
    pred = np.array([[np.argmax(q["scores"][m]) for m in METHODS] for q in items])
    ok = (pred==np.array([q["label"] for q in items])[:,None]).astype(int)
    size = np.array([len(r["answers"]) for r in rows])
    by_video = np.add.reduceat(ok,np.r_[0,np.cumsum(size)[:-1]],axis=0)
    counts = dict(zip(METHODS,ok.sum(axis=0).tolist()))
    mean = dict(zip(METHODS,((by_video/size[:,None]).mean(0)*100).round(3).tolist()))
    before = ok[:,METHODS.index("four")]
    fixed = dict(zip(METHODS,((ok==1)&(before[:,None]==0)).sum(0).tolist()))
    lost = dict(zip(METHODS,((ok==0)&(before[:,None]==1)).sum(0).tolist()))
    loss = np.add.reduceat(((ok==0)&(before[:,None]==1)).astype(int),np.r_[0,np.cumsum(size)[:-1]],axis=0)
    # Resample whole sources. Multiple questions on a clip stay together.
    rng = np.random.default_rng(SEED)
    diff = by_video[:,-1,None]-by_video
    draws = []
    for _ in range(40):
        b = rng.integers(0,len(rows),size=(250,len(rows)))
        d = diff[b].sum(axis=1)
        denom = size[b].sum(1)
        avoid = loss[:,2]-loss[:,-1]
        draws.append(np.column_stack([d,avoid[b].sum(1)])/denom[:,None]*100)
    ci = np.percentile(np.concatenate(draws),[2.5,97.5],axis=0).T.round(3)
    return dict(n=len(items),clips=len(rows),correct=counts,group_pct=mean,fixed=fixed,lost=lost,
                changed=dict(zip(METHODS,(pred!=pred[:,1,None]).sum(0).tolist())),
                guarded_delta={k:dict(pp=round((counts["guarded"]-v)*100/len(items),3),
                                   ci=ci[j].tolist()) for j,(k,v) in enumerate(counts.items())},
                avoided_per_100_ci=ci[-1].tolist(),
                reason=dict(Counter(q["reason"] for q in items)))


def speed(trials):
    index = [i for i in range(256) if i%SIZE<2]
    check([r["index"] for r in trials]==index,"Unexpected timing sources")
    matrix = np.asarray([[[p[k] for k in TIMED] for p in r["rounds"]] for r in trials],float)
    check(matrix.shape==(16,3,3) and np.isfinite(matrix).all() and matrix.min()>0,"Bad latency")
    typical = np.median(matrix,axis=1)
    return dict(ms=dict(zip(TIMED,np.median(typical,axis=0).round(3).tolist())),
                per_video=typical.round(3).tolist(),
                paired_saving=round(float(np.median(1-typical[:,2]/typical[:,1]))*100,2),
                faster=int(sum(typical[:,2]<typical[:,1])))


def diagnostic(state):
    """Post hoc controls only. Neither control is used by the deployed policy."""
    pairs = []
    for q in answers(state):
        b = int(np.argmax(q["scores"]["four"]))
        idx = q["rule"]["on"] if q["rule"]["path"]=="light" else b
        pairs.append([b==q["label"],idx==q["label"]])
    first,always = np.asarray(pairs).T
    clips = [r for r in state if r["group"]==GROUPS[0]]
    # Move all lamp observations of one video together. Keep each recipient's
    # question, options and four-frame prediction intact. No refit or search.
    heads = [next(q["evidence"] for q in r["answers"] if q["rule"]["path"]=="light") for r in clips]
    scores = np.zeros((len(clips),len(clips)),int)
    for i,r in enumerate(clips):
        for q in r["answers"]:
            rule = q["rule"]
            b = q["scores"]["four"]
            if rule["path"]!="light":
                scores[i] += int(np.argmax(b)==q["label"])
                continue
            check(q["evidence"]==heads[i],"Lamp evidence must be shared per clip")
            for j,obs in enumerate(heads):
                v = decide(rule,b,obs)["final"]
                scores[i,j] += int(np.argmax(v)==q["label"])
    actual = int(np.trace(scores))
    rng = np.random.default_rng(SEED)
    index = np.arange(len(clips))
    draws = np.array([scores[index,rng.permutation(index)].sum() for _ in range(10000)])
    return dict(constant_on=dict(correct=int(always.sum()),lost=int((first & ~always).sum()),
                                 fixed=int((~first & always).sum())),
                shuffle=dict(actual=actual,mean=float(draws.mean()),n=len(draws),
                             interval=np.percentile(draws,[2.5,97.5]).tolist(),
                             at_least=int((draws>=actual).sum())))


def compute(manifest,records,times):
    probe = validate(manifest,records)
    lamps = [q for q in answers(records) if q["rule"]["path"]=="light" and q["rule"]["off"]>=0]
    direct = dict(n=len(lamps),always_on=sum(q["rule"]["on"]==q["label"] for q in lamps),
                  correct={k:sum(int(np.argmax(q["scores"][k]))==q["label"] for q in lamps)
                           for k in METHODS})
    return dict(dev=probe,all=evaluate(records),state=evaluate(records[:128]),
                transfer=evaluate(records[128:]),speed=speed(times),
                lamp_diagnostic=direct,posthoc=diagnostic(records[:128]),
                groups={g:evaluate([r for r in records if r["group"]==g]) for g in GROUPS})


def records():
    return [json.loads(l) for l in (PUBLIC/"scores.jsonl").read_bytes().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",action="store_true")
    if parser.parse_args().build:
        src = OUT/"test"
        rows = [load(src/f"video-{i}.json") for i in range(256)]
        times = [load(src/f"time-{i}.json") for i in range(16)]
        policy = load(src/"policy.json")
        summary = compute(policy,rows,times)
        save(PUBLIC/"summary.json",summary)
        save(PUBLIC/"policy.json",policy)
        save(PUBLIC/"times.json",times)
        (PUBLIC/"scores.jsonl").write_text("".join(json.dumps(v,allow_nan=False,separators=(",",":"))
                                                +"\n" for v in rows),"utf8")
    s = compute(load(PUBLIC/"policy.json"),records(),load(PUBLIC/"times.json"))
    check(s==load(PUBLIC/"summary.json"),"Incorrect summary")
    print("Verified 128 historical training records, 256 videos, 379 questions and 144 timed calls.")
    for key in ("state","transfer","all"):
        x = s[key]
        print(key,x["correct"],x["lost"],x["guarded_delta"]["four"])
    print(s["speed"])


if __name__=="__main__":
    main()
