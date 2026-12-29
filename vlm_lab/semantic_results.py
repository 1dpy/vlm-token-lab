"""Recompute R24 scores, paired cluster intervals and timings from numbers only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from .bridge_results import check, file_hash, load, save
from .get_siglip import SPEC
from .semantic import compare
from .semantic_data import METADATA, OUT, PUBLIC, ARCHIVES, SIZES, MISSING

TASKS = tuple(ARCHIVES)
CHECKED = ("semantic","semantic_data","semantic_encoder","semantic_study","four_live","bridge",
           "bridge_study","bridge_eval","order_probe","media","evidence","replay_runner","replay_kernels")
SEED = 2401


def validate(policy,rows):
    check(policy["code"]=={k:file_hash(k) for k in CHECKED},"Changed code")
    spec = Path("docs/24-protocol.md").read_bytes().replace(b"\r\n",b"\n")
    check(sha256(spec).hexdigest()==policy["protocol"],"Changed protocol")
    check(policy["verifier"]==SPEC and policy["metadata"]==METADATA,"Changed input manifest")
    old = load(Path("examples/bridge/design.json"))
    seen = set(old["prior"])|{r[2] for r in old["sources"]}
    check(len(seen)==1660 and policy["model"]==old["model"],"Changed reference")
    check([r["task"] for r in rows]==[t for t,n in zip(TASKS,SIZES) for _ in range(n)],
          "Missing clips")
    for t,count in zip(TASKS,(103,112,127,60)):
        part = [r for r in rows if r["task"]==t]
        ids = [r["idx"] for r in part]
        check(ids==sorted(set(ids)) and min(ids)>=0 and max(ids)<200,"Corrupt indices")
        check(len({r["group"] for r in part})==count,"Unexpected group count")
        if t=="action_sequence":
            check(not set(ids).intersection(MISSING),"Missing media")
    check(len({r["group"] for r in rows})==402,"Unexpected shared source group")
    for r in rows:
        h = r["sha"]
        check(h not in seen and len(bytes.fromhex(h))==32 and len(bytes.fromhex(r["group"]))==32,
              "Duplicate video or invalid hash")
        seen.add(h)
        check(type(r["answer"]) is int and r["answer"] in range(4),"Invalid answer")
        check(r["kept"]==176 and 0<=r["links"]<=80 and max(np.diff(r["anchors"]))<=4,
              "Unexpected visual budget")
        s = r["scores"]
        check(all(np.shape(v)==(4,) and np.isfinite(v).all() for v in s.values()),"Invalid score")
        def rerun(name):
            return compare(r["evidence"],r["times"],r["anchors"],s[name])
        methods,detail = rerun("four")
        check(detail["cut"]==r["cut"],"Change point mismatch")
        methods.update(fused_flip=rerun("flip")[0]["fused"],fused_drop=rerun("drop")[0]["fused"])
        check(set(s)==set(methods)|{"full","four","flip","drop"},"Unknown methods")
        for k,v in methods.items():
            check(np.allclose(v,s[k],rtol=0,atol=1.e-9),"Fusion mismatch: "+k)


def prediction(row,k):
    s = row["scores"][k]
    # An exact tie chooses the first *displayed* option, including reversed order.
    return len(s)-1-int(np.argmax(s[::-1])) if k in ("flip","fused_flip") else int(np.argmax(s))


def summarize(rows):
    y = np.array([r["answer"] for r in rows])
    pred = {k:np.array([prediction(r,k) for r in rows]) for k in rows[0]["scores"]}
    correct = {k:(p==y).astype(int) for k,p in pred.items()}
    groups,ids = np.unique([r["group"] for r in rows],return_inverse=True)
    count = np.bincount(ids)
    means = {k:round(100*float((np.bincount(ids,weights=v)/count).mean()),4)
             for k,v in correct.items()}
    refs = ["four","full","single","single8","best","mean4","mean8","ends","pooled4",
            "vision","reverse","flat","no_density","fused_drop"]
    pairs = [("fused",r) for r in refs]+[("four","drop"),("best","mean8"),("best","single8")]
    diff = np.stack([correct[m]-correct[ref] for m,ref in pairs],axis=1)
    totals = np.stack([np.bincount(ids,weights=d) for d in diff.T],axis=1)
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(50):
        b = rng.integers(0,len(groups),size=(200,len(groups)))
        draws.append(100*totals[b].sum(1)/count[b].sum(1)[:,None])
    bounds = np.percentile(np.concatenate(draws),[2.5,97.5],axis=0)
    result = {}
    for j,(k,ref) in enumerate(pairs):
        d = diff[:,j]
        result[k+"-"+ref] = dict(fixed=int(sum(d>0)),lost=int(sum(d<0)),
                                 pp=round(100*float(d.mean()),4),ci=bounds[:,j].round(4).tolist())
    return dict(n=len(rows),groups=len(groups),paired=result,group_pct=means,
                directed=sum(r["cut"] is not None for r in rows),
                correct={k:int(v.sum()) for k,v in correct.items()},
                flip_changed={k:int(sum(pred[k]!=pred[f])) for k,f in
                              [("four","flip"),("fused","fused_flip")]})


def timing(rows,trials):
    expected = [(r["task"],r["idx"]) for task in TASKS for r in
                [s for s in rows if s["task"]==task][:4]]
    check([(r["task"],r["idx"]) for r in trials]==expected,"Wrong speed sample")
    matrix = np.array([[[p[k] for k in ("four","semantic")] for p in t["rounds"]] for t in trials])
    check(matrix.shape==(16,4,2) and np.isfinite(matrix).all() and (matrix>0).all(),"Invalid times")
    base,final = np.median(matrix,axis=1).T
    return dict(four_ms=round(float(np.median(base)),3),fused_ms=round(float(np.median(final)),3),
                change_pct=round(100*float(np.median(final/base-1)),2),
                slower=int(sum(final>base)),per_clip=np.c_[base,final].round(3).tolist())


def compute(policy,rows,trials):
    validate(policy,rows)
    overall = summarize(rows)
    main = overall["paired"]
    result = dict(overall=overall,by_task={t:summarize([r for r in rows if r["task"]==t])
                                           for t in TASKS},
                  without_transition=summarize([r for r in rows if r["task"]!=TASKS[-1]]),
                  timing=timing(rows,trials),
                  both_positive=all(main[k]["ci"][0]>0 for k in ("fused-four","fused-mean8")))
    return result


def records():
    return [json.loads(line) for line in (PUBLIC/"scores.jsonl").read_bytes().splitlines()]


def verify_overlap():
    from .bridge_data import TASKS as OLD_TASKS
    old = [json.loads(line) for line in Path("examples/bridge/scores.jsonl").read_bytes().splitlines()]
    pool = {r["sha"] for t,n in zip(OLD_TASKS,(96,96,32))
            for r in [x for x in old if x["task"]==t][:n]}
    values = load(PUBLIC/"overlap.json")
    check(len(pool)==224 and set(values)=={r["sha"] for r in records()},"Audit coverage")
    check(all(d in pool and reverse in (0,1) and 0<=dist<=255 for d,reverse,dist in values.values()),
          "Damaged similarity audit")
    return min(v[2] for v in values.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",action="store_true")
    args = parser.parse_args()
    if args.build:
        folder = OUT/"test"
        rows = [load(p) for t in TASKS for p in sorted(folder.glob(t+"-*.json"),
                key=lambda path:int(path.stem.split("-")[-1]))]
        trials = [load(folder/f"speed-{i}.json") for i in range(16)]
        policy = load(folder/"policy.json")
        report = compute(policy,rows,trials)
        PUBLIC.mkdir(exist_ok=True,parents=True)
        save(PUBLIC/"policy.json",policy)
        save(PUBLIC/"summary.json",report)
        save(PUBLIC/"latency.json",trials)
        save(PUBLIC/"overlap.json",load(OUT/"overlap.json"))
        (PUBLIC/"scores.jsonl").write_text("".join(json.dumps(r,separators=(",",":"),
                    allow_nan=False)+"\n" for r in rows),encoding="utf8")
    result = compute(load(PUBLIC/"policy.json"),records(),load(PUBLIC/"latency.json"))
    check(result==load(PUBLIC/"summary.json"),"Summary mismatch")
    print("Closest three-view RGB comparison:",verify_overlap())
    print("Verified 542 videos, 402 groups and 128 timed calls.")
    print("Overall",result["overall"]["correct"])
    print("Paired",result["overall"]["paired"]["fused-four"])
    print("Fusion",result["overall"]["paired"]["fused-mean8"])
    print("Timing",result["timing"])


if __name__=="__main__":
    main()
