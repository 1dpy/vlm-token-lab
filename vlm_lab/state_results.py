"""Offline reconstruction of the additional R25 transfer check."""
import argparse
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import numpy as np

from .balance import combine
from .bridge_results import check, file_hash, save, load
from .semantic import compare
from .semantic_data import PUBLIC as REFERENCE
from .semantic_results import records, prediction
from .state_data import PUBLIC, OUT, DIGEST


def validate(policy, rows):
    check(policy["state"]==DIGEST and policy["extra"]=={k:file_hash(k) for k in
          ("balance","state_study","state_data")},"Changed transfer study")
    check({k:policy[k] for k in load(REFERENCE/"policy.json")}==load(REFERENCE/"policy.json"),
          "Changed R24 reference")
    plan = Path("docs/25-protocol.md").read_bytes().replace(b"\r\n",b"\n")
    check(sha256(plan).hexdigest()==policy["plan"],"Protocol mismatch")
    old = load(Path("examples/bridge/design.json"))
    seen = set(old["prior"])|{r[2] for r in old["sources"]}|{r["sha"] for r in records()}
    check(len(seen)==2202 and [r["idx"] for r in rows]==list(range(200)),"Missing video")
    for r in rows:
        h = r["sha"]
        check(h not in seen and len(bytes.fromhex(h))==32,"Duplicate video")
        seen.add(h)
        check(type(r["answer"]) is int and r["answer"] in range(3) and isinstance(r["semantic"],bool),
              "Invalid label")
        s = r["scores"]
        check(all(np.shape(v)==(3,) and np.isfinite(v).all() for v in s.values()),"Invalid score")
        ev,t,a = r["evidence"],r["times"],r["anchors"]
        new,ans,_ = combine(r["cycle"],r["rotations"],ev,t,a,r["semantic"])
        old = compare(ev,t,a,s["four"])[0]
        new.update(r24=old["fused"],plain_average=old["mean8"],plain_peak=old["best"])
        check(set(new)|{"full","four","flip"}==set(s) and ans==r["choice"],"Invalid policy")
        for k,v in new.items():
            check(np.allclose(s[k],v,atol=1.e-9,rtol=0),"Changed score: "+k)
        flipped = r["check"]
        check(bool(flipped)==(r["idx"]%10==0),"Changed permutation sample")
        if flipped:
            check(flipped["index"] in range(3) and len(flipped["logits"])==3 and
                  np.isfinite(flipped["logits"]).all() and
                  flipped["logits"][flipped["index"]]==max(flipped["logits"]),"Invalid reverse")


def summary(rows):
    n = len(rows)
    def guess(r,k):
        return r["choice"] if k=="final" else prediction(r,k)
    ok = {k:np.array([int(guess(r,k)==r["answer"]) for r in rows]) for k in rows[0]["scores"]}
    sample = np.random.default_rng(2501).integers(0,n,(10000,n))
    paired = {}
    for k in ("four","full","r24","plain_peak","plain_average","balanced","peak","average"):
        d = ok["final"]-ok[k]
        ci = np.percentile(d[sample].mean(axis=1)*100,[2.5,97.5])
        paired[k] = dict(fixed=int(sum(d>0)),lost=int(sum(d<0)),pp=round(100*float(d.mean()),4),
                         ci=ci.round(4).tolist())
    return dict(n=n,correct={k:int(v.sum()) for k,v in ok.items()},paired=paired)


def compute(policy,rows):
    validate(policy,rows)
    flipped = [r for r in rows if r["check"]]
    changes = lambda r: prediction(r,"four")!=prediction(r,"flip")
    return dict(overall=summary(rows),descriptive=summary([r for r in rows if r["semantic"]]),
                short=summary([r for r in rows if not r["semantic"]]),
                sensitivity=dict(n=len(flipped),base_changed=sum(map(changes,flipped)),
                       final_changed=sum(r["choice"]!=r["check"]["index"] for r in flipped),
                       max_delta=max(float(np.max(np.abs(np.subtract(r["scores"]["final"],
                                 r["check"]["logits"])))) for r in flipped)))


def group_codes():
    """Post-hoc diagnosis only. Anonymous IDs indicate identical option wording."""
    from .state_data import rows
    ids,groups = {},{}
    result = []
    for i,_,r in rows():
        family = groups.setdefault(r["question"].split()[0],len(groups))
        aliases = [ids.setdefault(s,len(ids)) for s in r["candidates"]]
        result.append([family,aliases])
    return result


def collapse(rows,codes):
    check(len(codes)==len(rows) and all(len(set(a))==len(a)==3 and
          all(type(i) is int and i>=0 for i in a) for _,a in codes),"Invalid option codes")
    result = {}
    for group,n in enumerate([49,61,67,23]):
        subset = [(r,a) for r,(k,a) in zip(rows,codes) if k==group]
        check(len(subset)==n,"Unexpected question family")
        result[str(group)] = dict(n=n)
        for key in ("four","r24","balanced","final"):
            picks = [r["choice"] if key=="final" else prediction(r,key) for r,_ in subset]
            counts = Counter(a[p] for p,(_,a) in zip(picks,subset))
            correct = sum(p==r["answer"] for p,(r,_) in zip(picks,subset))
            result[str(group)][key] = [int(correct),max(counts.values())]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",action="store_true")
    args = parser.parse_args()
    if args.build:
        policy = load(OUT/"policy.json")
        rows = [load(OUT/f"clip-{i}.json") for i in range(200)]
        report = compute(policy,rows)
        codes = group_codes()
        report["wording"] = collapse(rows,codes)
        PUBLIC.mkdir(exist_ok=True,parents=True)
        save(PUBLIC/"groups.json",codes)
        save(PUBLIC/"policy.json",policy)
        save(PUBLIC/"summary.json",report)
        (PUBLIC/"scores.jsonl").write_text("".join(json.dumps(r,separators=(",",":"),
                    allow_nan=False)+"\n" for r in rows),encoding="utf8")
    rows = [json.loads(l) for l in (PUBLIC/"scores.jsonl").read_bytes().splitlines()]
    report = compute(load(PUBLIC/"policy.json"),rows)
    report["wording"] = collapse(rows,load(PUBLIC/"groups.json"))
    check(report==load(PUBLIC/"summary.json"),"Summary mismatch")
    print("Verified 200 unused State Change videos.",report["sensitivity"])
    for k in ("overall","descriptive","short"):
        print(k,report[k]["n"],report[k]["correct"],report[k]["paired"]["r24"])


if __name__=="__main__":
    main()
