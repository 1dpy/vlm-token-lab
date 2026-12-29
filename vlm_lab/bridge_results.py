"""Recompute experiment 23 from numeric records only, with no model or media."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .bridge_data import OUT, PUBLIC, TASKS, TOTAL, HASHES

MODES = ("full", "quick", "four", "uniform", "nearest", "linear", "bridge")
TIMED = ("full","quick","four","bridge")
ERRORS = ("uniform","nearest","linear","bridge")
SEED = 20261229


def check(cond,msg):
    if not cond:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False,indent=2)+"\n","utf8")


def file_hash(name):
    return sha256(Path(__file__).with_name(name+".py").read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def check_data(config, rows):
    versions = config["code"]
    expected = {"bridge","bridge_eval","bridge_data","bridge_study","media","local_probe",
                "temporal","order_probe","replay_runner","replay_kernels","evidence"}
    check(set(versions)==expected and all(file_hash(k)==v for k,v in versions.items()), "Source hash changed")
    check(config["metadata"]==HASHES,"Dataset metadata changed")
    check(len(set(config["prior"]))==len(config["prior"])==1081,"Invalid historical hashes")
    old = set(config["prior"])
    seen, keys = set(),set()
    check(len(rows)==len(config["sources"])==sum(TOTAL),"Incomplete sample")
    check([r["task"] for r in rows]==[t for t,n in zip(TASKS,TOTAL) for _ in range(n)],"Bad task order")
    for source,r in zip(config["sources"],rows,strict=True):
        task,idx,h = source
        check((task,idx,h)==(r["task"],r["idx"],r["sha"]) and len(h)==64,"Source mismatch")
        check(0<=idx<200 and (task,idx) not in keys and h not in seen|old,"Duplicate or reused sample")
        seen.add(h)
        keys.add((task,idx))
        t = r["times"]
        check(len(t)==8 and np.isfinite(t).all() and min(np.diff(t))>=0,"Bad timestamps")
        a = r["anchors"]
        check(len(a)==len(set(a))==4 and a==sorted(a) and a[0]==0 and a[-1]==7
              and max(np.diff(a))<=4,"Bad frame selection")
        scores = r["scores"]
        n = len(scores["full"])
        check(set(scores)==set(MODES) and n in (2,3,4) and (n==4 or task==TASKS[2]),"Bad modes")
        check(all(len(s)==n and np.isfinite(s).all() for s in scores.values()),"Invalid logits")
        check(isinstance(r["answer"],int) and 0<=r["answer"]<n,"Invalid label")
        check(set(r["error"])==set(ERRORS) and all(-1.e-5<=e<=2 for e in r["error"].values()),
              "Invalid feature errors")


def distribution(logits):
    y = np.asarray(logits,dtype=np.float64)
    p = np.exp(y-y.max())
    return p/p.sum()


def js(p,q):
    m = (p+q)/2
    return .5*float((p*np.log(p/m)+q*np.log(q/m)).sum())


def interval(values, median=False):
    rng = np.random.default_rng(SEED)
    x = np.array(values,float)
    samples = rng.choice(x,(10000,len(x)),replace=True)
    reduction = np.median if median else np.mean
    return [round(float(z),6) for z in np.percentile(reduction(samples,axis=1),[2.5,97.5])]


def delta(ref,y):
    d = y.astype(int)-ref.astype(int)
    return dict(gain=int(sum(d>0)),loss=int(sum(d<0)),pp=round(100*float(d.mean()),4),
                ci=interval(100*d))


def summary(rows):
    n = len(rows)
    pred = {k:np.array([np.argmax(r["scores"][k]) for r in rows]) for k in MODES}
    labels = np.array([r["answer"] for r in rows])
    correct = {k:v==labels for k,v in pred.items()}
    probs = {k:[distribution(r["scores"][k]) for r in rows] for k in MODES}
    result = {}
    for k in MODES:
        values = dict(hits=int(correct[k].sum()),accuracy=round(100*float(correct[k].mean()),4))
        for ref in ("quick","full"):
            values["agree_"+ref] = int((pred[ref]==pred[k]).sum())
            values["js_"+ref] = round(float(np.mean([js(p,q) for p,q in zip(probs[ref],probs[k])])),8)
        if k in ERRORS:
            values["cos_error"] = round(float(np.mean([r["error"][k] for r in rows])),8)
        result[k] = values
    comparisons = {k:delta(correct[k],correct["bridge"]) for k in MODES if k!="bridge"}
    reconstruction = {}
    for k in ERRORS[:-1]:
        diff = [r["error"]["bridge"]-r["error"][k] for r in rows]
        reconstruction[k] = dict(diff=round(float(np.mean(diff)),8),ci=interval(diff),
                                 improved=sum(d<0 for d in diff),worse=sum(d>0 for d in diff))
    direct = {k:delta(correct[k],correct["four"]) for k in ("full","quick","bridge")}
    return dict(n=n,methods=result,bridge_vs=comparisons,four_vs=direct,feature_diff=reconstruction,
                adaptive=sum(r["anchors"]!=[0,2,5,7] for r in rows),
                repeated_times=sum(len(set(r["times"]))!=8 for r in rows))


def timing(rows, trials):
    expected=[]
    for t in TASKS:
        ids = [r["idx"] for r in rows if r["task"]==t]
        expected.extend((t,i) for i in sorted(ids,key=lambda j:sha256(f"bridge-23/{t}/{j}".encode()).digest())[:8])
    check([(a["task"],a["idx"]) for a in trials]==expected and len(trials)==24,"Timing sources differ")
    by = {k:[] for k in TIMED}
    for j,r in enumerate(trials):
        check(len(r["rounds"])==4,"Invalid rounds")
        for i,round_ in enumerate(r["rounds"]):
            shift = (i+j)%4
            check(tuple(v[0] for v in round_)==TIMED[shift:]+TIMED[:shift],"Order changed")
            for k,ms in round_:
                check(np.isfinite(ms) and ms>0,"Bad time")
                by[k].append(ms)
    a = {k:np.array(v).reshape(-1,4) for k,v in by.items()}
    medians = {k:round(float(np.median(v)),3) for k,v in a.items()}
    diffs = {}
    for k in TIMED[:-1]:
        d = 100*np.median(1-a["bridge"]/a[k],axis=1)
        diffs[k] = dict(median=round(float(np.median(d)),4),ci=interval(d,True),
                        faster=int((d>0).sum()))
    direct = {}
    for k in ("full","quick","bridge"):
        d = 100*np.median(1-a["four"]/a[k],axis=1)
        direct[k] = dict(median=round(float(np.median(d)),4),ci=interval(d,True),
                         faster=int((d>0).sum()))
    # Post-hoc load sensitivity check. Keep every observation in the primary estimate.
    blocks = []
    slow = np.median(a["quick"],axis=1)>1000.
    for segment in (~slow,slow):
        if not segment.any():
            continue
        part = {k:v[segment] for k,v in a.items()}
        blocks.append(dict(n=len(part["quick"]),slow=bool(slow[segment][0]),
                      ms={k:round(float(np.median(v)),3) for k,v in part.items()},
                      vs_quick={k:round(100*float(np.median(np.median(1-part[k]/part["quick"],axis=1))),3)
                                for k in ("bridge","four")}))
    return dict(clips=24,rounds=4,medians=medians,reduction_pct=diffs,four_reduction_pct=direct,
                posthoc_blocks=blocks,
                clips_with_fallback=sum(bool(r["fallbacks"]) for r in trials))


def compute(config,rows,timings):
    check_data(config,rows)
    aggregate = summary(rows)
    speed = timing(rows,timings)
    gate = (aggregate["bridge_vs"]["quick"]["ci"][0]>-5 and
            speed["reduction_pct"]["quick"]["median"]>=20)
    return dict(overall=aggregate,speed=speed,meets_goal=gate,
                tasks={k:summary([r for r in rows if r["task"]==k]) for k in TASKS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",action="store_true")
    args = parser.parse_args()
    folder = OUT/"test"
    if args.build:
        config = load(folder/"design.json")
        rows = [load(folder/f"{t}-{i}.json") for t,i,_ in config["sources"]]
        trials = [load(folder/f"speed-{i}.json") for i in range(24)]
        report = compute(config,rows,trials)
        PUBLIC.mkdir(parents=True,exist_ok=True)
        save(PUBLIC/"design.json",config)
        save(PUBLIC/"latency.json",trials)
        (PUBLIC/"scores.jsonl").write_text("".join(json.dumps(r,separators=(",",":"),
                      allow_nan=False)+"\n" for r in rows),encoding="utf8")
        save(PUBLIC/"summary.json",report)
    config = load(PUBLIC/"design.json")
    rows = [json.loads(line) for line in (PUBLIC/"scores.jsonl").read_bytes().splitlines()]
    report = compute(config,rows,load(PUBLIC/"latency.json"))
    check(report==load(PUBLIC/"summary.json"),"Incorrect summary")
    print("Verified 579 clips and 384 timed calls.")
    print(json.dumps(report["overall"]["bridge_vs"]["quick"]))
    print(json.dumps(report["speed"]))


if __name__=="__main__":
    main()
