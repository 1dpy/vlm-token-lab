"""Choose the development candidate by distribution fidelity only. Labels never enter choose()."""
import numpy as np
from .r27_results import lines, load, check, PUBLIC as PRIOR
from .r28_data import OUT, dump
from .retention import CANDIDATES


def logprob(x):
    a = np.asarray(x, dtype=float)
    if a.ndim!=2 or a.shape[1]!=3 or not np.isfinite(a).all():
        raise ValueError("Expected finite logits for three alternatives")
    a = a - a.max(axis=1,keepdims=True)
    return a - np.log(np.exp(a).sum(axis=1,keepdims=True))


def divergence(full, compressed):
    a,b=logprob(full),logprob(compressed)
    check(a.shape==b.shape,"Different sample count")
    return (np.exp(a)*(a-b)).sum(axis=1)


def choose(full, scores):
    losses={k:float(divergence(full,scores[k]).mean()) for k in CANDIDATES}
    return min(CANDIDATES,key=losses.__getitem__),losses


def development(records):
    original=lines(PRIOR/"videos.jsonl")
    items=[]
    for r,s in zip(original,records,strict=True):
        check(r["sha"]==s["sha"],"Development source")
        for a,b in zip(r["answers"],s["answers"],strict=True):
            check(a["qid"]==b["qid"],"Development question")
            check(set(b["scores"])=={"reuse","compact","uniform","region","region_early","pair","pair_early"},
                  "Missing development method")
            items.append((a,b))
    check(len(items)==470,"Incomplete development data")
    scores={k:np.array([b["scores"][k] for a,b in items]) for k in items[0][1]["scores"]}
    for k in ("full","drop","legacy","learned"):
        scores[k]=np.array([a["scores"][k] for a,b in items])
    winner,losses=choose(scores["full"],scores)
    pred={k:s.argmax(1) for k,s in scores.items()}
    y=np.array([a["label"] for a,b in items])
    hit={k:p==y for k,p in pred.items()}
    missed=hit["full"]&~hit["drop"]
    check(missed.sum()==27 and hit["drop"].sum()==203,"Historical controls")
    metrics={}
    for k,h in hit.items():
        metrics[k]=dict(correct=int(h.sum()),agree=int((pred[k]==pred["full"]).sum()),
                        kl=round(float(divergence(scores["full"],scores[k]).mean()),8),
                        restored=int((h&missed).sum()),lost=int((~h&hit["drop"]).sum()),
                        fixed=int((h&~hit["drop"]).sum()))
    overlap={k:round(float(np.mean([b["overlap"][k] for _,b in items])),3) for k in CANDIDATES}
    return dict(selected=winner,n=470,missed=int(missed.sum()),old_tiles=round(float(np.mean(
        [b["tiles"] for a,b in items])),3),overlap=overlap,metrics=metrics)


if __name__=="__main__":
    d=development([load(OUT/"dev"/f"{i}.json") for i in range(128)])
    dest=OUT/"choice.json"
    if dest.exists():
        check(load(dest)==d,"Changed development results")
    else:
        dump(dest,d)
    print(d)
