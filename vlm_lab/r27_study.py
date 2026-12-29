"""R27 paired video study. Inputs are shared only for accuracy, never across timed calls."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from .r27_data import ROOT,OUT,N_VIDEO,dump,key
from .adaptive_merge import select,apply,gate,describe,budget,uncertainty,K
from .change_frames import read
from .media import VideoRunner
from .r27_cache import prompt
from .r27_fit import WEIGHTS,FIT
from .temporal import mix
from .replay_runner import ReplayRunner
from .temporal_data import fingerprint

METHODS=("full","drop","legacy","constant","learned","drop144","learned144","drop208","learned208")
TIMED=("full","drop","legacy","learned","dynamic")
FILES=("adaptive_merge","r27_cache","r27_data","r27_fit","r27_study","r27_image","media",
       "local_probe","evidence","temporal","policy","llava","replay_runner","replay_kernels","change_frames")


def policy():
    fit=json.loads(FIT.read_bytes())
    if sha256(WEIGHTS.read_bytes()).hexdigest()!=fit["digest"]:
        raise ValueError("Gate mismatch")
    for name,d in fit["code"].items():
        if fingerprint(Path(__file__).with_name(name+".py"))!=d:
            raise ValueError("Training code mismatch")
    return torch.from_numpy(np.load(WEIGHTS,allow_pickle=False)).cuda(),fit


def freeze():
    import transformers
    from .video_study import verify_assets
    from .change_results import history,records
    cf,fit=policy()
    data=json.loads((ROOT/"questions.json").read_bytes())
    names=[key(d["name"]) for d in data]
    old=history()[0]|{r["sha"] for r in records()}
    if not {r["sha"] for r in fit["history"]}<=old or len(old)!=2658:
        raise ValueError("Missing historical provenance")
    if len(set(names))!=N_VIDEO or names!=sorted(names) or sum(len(x["questions"]) for x in data)!=470:
        raise ValueError("Unexpected R27 inputs")
    stamp=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),transformers=transformers.__version__,
               model=verify_assets(),gate=fit["digest"],questions=fingerprint(ROOT/"questions.json"),
               images=fingerprint(ROOT/"image/queries.json"),sources=names,
               code={n:fingerprint(Path(__file__).with_name(n+".py")) for n in FILES},
               protocol=fingerprint(Path("docs/27-protocol.md")))
    path=OUT/"freeze.json"
    if path.exists() and stamp!=json.loads(path.read_bytes()):
        raise ValueError("Plan, inputs or algorithm changed")
    if not path.exists():
        dump(path,stamp)
    return stamp,old


def short_scores(engine,ids,x,kept,letters):
    # Right-padding preserves causal attention and gives all variants the same graph buckets.
    inp=engine.inputs(ids,x,kept)
    tokens=inp["input_ids"][0]
    if isinstance(engine,ReplayRunner) and len(tokens)<=448:
        size=next(s for s in (320,352,384,416,448) if len(tokens)<=s)
        h,_=engine.hidden(tokens,x,30,size)
        end=engine.net.model.text_model.norm(h)[:,-1:]
        codes=[engine.tok.encode(" "+c,add_special_tokens=False) for c in letters]
        if any(len(c)!=1 for c in codes):
            raise ValueError("Single-token options required")
        return engine.net.lm_head(end)[0,0,[c[0] for c in codes]].float().tolist()
    return engine.predict(inp,letters)[1]


def mixture(v,att,plan,coef):
    m=describe(v,v,plan.kept,att,(8,8,8))
    return m,apply(m,coef)


def all_scores(engine,v,times,stem,options,coef,threshold):
    text,letters=prompt(stem,options)
    ids,span=engine.prompt(text,times)
    att=engine.score(ids,span,v)
    scores=dict(full=engine.predict(engine.inputs(ids,v,list(range(512))),letters)[1])
    sets={}
    for k in (K,144,208):
        suffix="" if k==K else str(k)
        plan=select(v,att,k)
        kept=plan.kept
        if len(set(kept))!=k or sorted(kept)!=kept:
            raise ValueError("Budget or index mismatch")
        sets[str(k)]=sha256(np.array(kept,dtype="<i4").tobytes()).hexdigest()
        m,fused=mixture(v,att,plan,coef)
        def score(x):
            return short_scores(engine,ids,x,kept,letters)
        scores["drop"+suffix]=score(m.base)
        scores["learned"+suffix]=score(fused)
        if k==K:
            scores["legacy"]=score(mix(v,plan,"project")[0])
            scores["constant"]=score(apply(m))
            g=gate(m.features,coef)[m.support]
            stats=[len(g),float(g.mean()) if len(g) else 0.,float(g.std(unbiased=False)) if len(g) else 0.]
    return dict(scores=scores,sets=sets,entropy=uncertainty(att),budget=budget(att,threshold),gate=stats)


def single(engine,frames,times,stem,options,method,coef,threshold):
    text,letters=prompt(stem,options)
    ids,span=engine.prompt(text,times)
    v=engine.encode(frames)[0]
    if method=="full":
        return engine.predict(engine.inputs(ids,v,list(range(512))),letters)[1],512
    att=engine.score(ids,span,v)
    k=budget(att,threshold) if method=="dynamic" else K
    plan=select(v,att,k)
    if method=="drop":
        values=v[plan.kept]
    elif method=="legacy":
        values=mix(v,plan,"project")[0]
    elif method in ("learned","dynamic"):
        values=mixture(v,att,plan,coef)[1]
    else:
        raise ValueError(method)
    return short_scores(engine,ids,values,plan.kept,letters),len(plan.kept)


def media(row):
    src=ROOT/"video"/row["name"]
    frames,t,h,sign=read(src.with_suffix(".npz"))
    if sha256(src.with_suffix(".mp4").read_bytes()).hexdigest()!=h:
        raise ValueError("Media changed")
    return frames,t,h,sign


def timed(engine,data,coef,threshold):
    for i,row in enumerate(data[:15]):
        dest=OUT/"times"/f"{i}.json"
        saved=json.loads((OUT/"eval"/f"{i}.json").read_bytes())
        if dest.exists():
            continue
        frames,t,h,_=media(row)
        sample=saved["answers"][0]
        q=row["questions"][0]
        trials=[]
        for r in range(-1,3):
            offset=(i+max(r,0))%len(TIMED)
            ms={}
            for method in TIMED[offset:]+TIMED[:offset]:
                torch.cuda.synchronize()
                start=perf_counter()
                logits,k=single(engine,frames,t,q["question"],q["options"],method,coef,threshold)
                torch.cuda.synchronize()
                dt=(perf_counter()-start)*1000
                target=method if method!="dynamic" else "learned"+str(sample["budget"])
                if k!=(sample["budget"] if method=="dynamic" else 512 if method=="full" else K):
                    raise ValueError("Timing budget")
                if not np.allclose(logits,sample["scores"][target],rtol=0,atol=1e-5):
                    raise ValueError("Timing score mismatch")
                ms[method]=round(dt,3)
            if r>=0:
                trials.append(ms)
        dump(dest,dict(sha=h,trials=trials))
        print("timed",i+1,flush=True)


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    stamp,old=freeze()
    coef,fit=policy()
    threshold=fit["threshold"]
    data=json.loads((ROOT/"questions.json").read_bytes())
    engine=ReplayRunner(VideoRunner())
    frames_seen=set()
    try:
        for i,row in enumerate(data):
            dest=OUT/"eval"/f"{i}.json"
            frames,t,h,signature=media(row)
            if h in old or signature in frames_seen:
                raise ValueError("Prior or duplicated clip")
            old.add(h)
            frames_seen.add(signature)
            if dest.exists():
                prior=json.loads(dest.read_bytes())
                if prior["sha"]!=h or prior["frames"]!=signature or prior["source"]!=key(row["name"]):
                    raise ValueError("Stale source")
                continue
            v=engine.encode(frames)[0]
            answers=[]
            for q in row["questions"]:
                result=all_scores(engine,v,t,q["question"],q["options"],coef,threshold)
                result.update(label=q["answer_id"],qid=q["id"])
                answers.append(result)
            dump(dest,dict(sha=h,source=key(row["name"]),frames=signature,answers=answers))
            if (i+1)%4==0 or i==0:
                print(i+1,"/",len(data),flush=True)
        timed(engine,data,coef,threshold)
    finally:
        engine.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    if p.parse_args().freeze:
        print(freeze()[0]["gate"])
    else:
        run()
