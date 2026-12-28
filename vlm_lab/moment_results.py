"""Summarize saved Action Localization evidence and paired answers."""
from pathlib import Path
import json

import numpy as np

MODES = ("uniform","motion","wrong","semantic","quarter","question")
ROOT = Path("examples/moments")


def compare(groups):
    """Each pair is (total change, number of trials) for one source."""
    values = np.asarray(groups,dtype=np.float64)
    rng = np.random.default_rng(20261229)
    indices = rng.integers(len(groups),size=(10000,len(groups)))
    delta, n = values[indices].sum(axis=1).T
    return dict(pp=round(float(100*sum(values[:,0])/sum(values[:,1])),4),
                ci=np.round(np.percentile(100*delta/n,[2.5,97.5]),4).tolist())


def count(row,key):
    return len(set(row["indices"][key]).intersection(row["targets"]))


def evidence(records):
    rows = [r for r in records if len(r["targets"])<36]
    assert all(len(r["targets"])>0 and len(r["times"])==36 for r in records)
    summary = {}
    for k in MODES:
        counts = [count(r,k) for r in rows]
        summary[k] = dict(hits=sum(counts), total=8*len(rows),
                          no_hit=counts.count(0),
                          both=sum(p[0]<18<=p[-1] for p in (r["indices"][k] for r in rows)),
                          delta=compare([(count(r,"question")-count(r,k),8) for r in rows]))
    return summary


def results(records):
    assert len(records)==len(set(r["source"] for r in records))==200
    by_id = {r["row"]: r for r in records}
    assert set(by_id)==set(range(200))
    for r in records:
        assert r["other"]!=r["row"] and by_id[r["other"]]["split"]==r["split"]
        assert set(r["indices"])==set(MODES)
        assert r["correct"] in list("ABCD")
        for key,values in r["indices"].items():
            assert len(values)==8 and values==sorted(set(values)) and 0<=values[0]<values[-1]<36
        assert r["indices"]["uniform"] == list(range(0,36,5))
        assert r["indices"]["question"][0]<18<=r["indices"]["question"][-1]
    dev = [r for r in records if r["split"]=="dev"]
    test = [r for r in records if r["split"]=="test"]
    assert len(dev)==40 and len(test)==160
    assert sum(len(r["targets"])<36 for r in test)==120
    delta = []
    qa = {k:dict(correct=0,invalid=0) for k in ("uniform","question")}
    for r in test:
        assert r["tokens"]["uniform"]==r["tokens"]["question"]>0
        hits=[]
        for k in qa:
            a=r["predictions"][k]
            assert a in [None,*"ABCD"]
            hits.append(int(a==r["correct"]))
            qa[k]["correct"]+=hits[-1]
            qa[k]["invalid"]+=int(a is None)
        delta.append(hits[1]-hits[0])
    qa.update(n=len(test),gain=delta.count(1),loss=delta.count(-1),
              delta=compare([(d,1) for d in delta]),
              visual_tokens=sum(r["tokens"]["uniform"] for r in test))
    return dict(dev=evidence(dev),test=evidence(test),qa=qa)


def main():
    import sys
    if "--build" in sys.argv:
        from .moment_study import WORK,cases,metrics
        path = WORK/"answers.jsonl"
        books = {r["row"]:r for r in (json.loads(line) for line in path.read_bytes().splitlines())}
        assert len(books)==160
        records = []
        for row in cases():
            item = metrics(row)
            if row["split"]=="test":
                record = books[row["row"]]
                assert all(record[k]==v for k,v in item.items())
                item=record
            records.append(item)
        stats=results(records)
        ROOT.mkdir(exist_ok=True,parents=True)
        (ROOT/"frames.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records),encoding="utf8")
        (ROOT/"summary.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
    else:
        stats = results([json.loads(x) for x in (ROOT/"frames.jsonl").read_bytes().splitlines()])
        assert stats==json.loads((ROOT/"summary.json").read_bytes())
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    main()
