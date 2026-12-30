"""Ridge-regularized shared option score. Only fit/dev are accessible to the optimizer."""
from hashlib import sha256
import numpy as np
import torch

from .r29_cache import version
from .r29_data import SIZES,ROOT,OUT,key,held,dump,check,load,history

FEATURES=("context","kept","omitted")
MODELS={"text":("text",),"context":("context",),"visual":("kept","omitted"),
        "kept":("context","kept"),"plain":FEATURES,"correct":FEATURES}
GRID=(.001,.01,.1,1.0)


def uncertainty(base):
    a=np.sort(base.astype(np.float64),axis=-1)
    return 1/(1+a[...,2:3]-a[...,1:2])


def centered(x):
    x=x.astype(np.float64)
    return x-x.mean(-2,keepdims=True)


def features(data,method,scales):
    parts=[]
    for name in MODELS[method]:
        z=centered(data[name])
        parts.append(z/scales[name])
    x=np.concatenate(parts,axis=-1)
    return x if method=="plain" else x*uncertainty(data["base"])[...,None]


def fit(x,base,labels,ridge,protect):
    # Labels never enter the test-time uncertainty factor.
    f,b=torch.from_numpy(x),torch.as_tensor(base,dtype=torch.float64)
    y=torch.as_tensor(labels,dtype=torch.long)
    w=torch.zeros(f.shape[-1],dtype=torch.float64,requires_grad=True)
    weight=1.+(.5 if protect else 0.)*(b.argmax(1)==y).double()
    solver=torch.optim.LBFGS([w],max_iter=160,tolerance_grad=1e-9,tolerance_change=1e-12,
                             line_search_fn="strong_wolfe")
    def loss():
        solver.zero_grad()
        ce=torch.nn.functional.cross_entropy(b+f@w,y,reduction="none")
        obj=(ce*weight).sum()/weight.sum()+.5*ridge*w.square().sum()
        obj.backward()
        return obj
    solver.step(loss)
    return w.detach().numpy()


def score(data,method,params):
    return data["base"].astype(float)+features(data,method,params) @ params["w_"+method]


def nll(z,y):
    return float(np.mean(np.logaddexp.reduce(z.astype(float),axis=1)-z[np.arange(len(y)),y]))


def data_for(split,seen):
    check(split in ("fit","dev"),"No confirmation data in training")
    rows=load(ROOT/(split+".json"))
    check(len(rows)==SIZES[split],"Wrong size")
    names=["base","text",*FEATURES]+(["full"] if split=="dev" else [])
    stamp=version(split)
    d={k:[] for k in names}
    answers=[]
    header=[]
    for i,r in enumerate(rows):
        with np.load(OUT/split/f"{i}.npz",allow_pickle=False) as f:
            check(str(f["version"])==stamp,"Stale cache")
            h,s=str(f["sha"]),str(f["frames"])
            check(h not in seen[0] and s not in seen[1],"Overlap")
            seen[0].add(h)
            seen[1].add(s)
            for k in d:
                d[k].append(f[k])
        for q in r["questions"]:
            check(not held(q),"Reserved stem")
            answers.append(q["answer_id"])
        header.append([key(r["name"]),h,s,len(r["questions"])])
    return {k:np.concatenate(v) for k,v in d.items()},np.array(answers),header


def digest(params):
    h=sha256()
    for k in sorted(params):
        h.update(k.encode()+np.asarray(params[k],dtype="<f8").tobytes())
    return h.hexdigest()


def train():
    torch.set_num_threads(1)
    seen=history()
    a,y,fit_ids=data_for("fit",seen)
    b,t,dev_ids=data_for("dev",seen)
    check((len(y),len(t))==(1089,265),"Expected questions")
    scales={k:float(np.mean(np.sum(centered(a[k])**2,axis=-1))**.5) for k in ("text",*FEATURES)}
    check(min(scales.values())>0,"Empty feature")
    params={"s_"+k:v for k,v in scales.items()}
    report=dict(fit=fit_ids,dev=dev_ids,grid=list(GRID),selection={})
    dev={"retain":b["base"],"full":b["full"]}
    for method in MODELS:
        x=features(a,method,scales)
        u=features(b,method,scales)
        candidates=[fit(x,a["base"],y,r,method!="plain") for r in GRID]
        scores=np.stack([b["base"]+u@w for w in candidates])
        losses=[nll(z,t) for z in scores]
        best=min(range(len(GRID)),key=lambda j:(losses[j],-GRID[j]))
        w=candidates[best]
        params["w_"+method]=w
        report["selection"][method]=dict(index=best,loss=losses,dimensions=len(w),
                fit_hits=int(((a["base"]+x@w).argmax(1)==y).sum()))
        dev[method]=scores[best]
    report.update(digest=digest(params),fit_retain=int((a["base"].argmax(1)==y).sum()),
                  labels=t.tolist(),scores={k:v.tolist() for k,v in dev.items()})
    print({k:int((v.argmax(1)==t).sum()) for k,v in dev.items()})
    print(report["selection"])
    path=OUT/"training.json"
    if path.exists():
        check(report==load(path),"Changed training")
    else:
        dump(path,report)
    np.savez(OUT/"private.npz",**params)


def weights():
    with np.load(OUT/"private.npz",allow_pickle=False) as f:
        check(digest(f)==load(OUT/"training.json")["digest"],"Wrong weights")
        return {k.removeprefix("s_"):f[k] for k in f}


if __name__=="__main__":
    train()
