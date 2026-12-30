"""Recompute the paired comparisons from CPU-only numeric records."""
import argparse
import json
from pathlib import Path
import numpy as np

from .r27_data import PUBLIC,OUT,N_VIDEO,N_IMAGE,dump,key
from .temporal_data import fingerprint

SEED=2701
BASE=("full","drop","legacy","constant","learned")
VIDEO=BASE+("drop144","learned144","drop208","learned208")
TIMED=("full","drop","legacy","learned","dynamic")


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def load(f):
    return json.loads(f.read_bytes())


def lines(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def hist():
    old=load(Path("examples/bridge/design.json"))
    hashes=set(old["prior"])|{r[2] for r in old["sources"]}
    for path in ("semantic","semantic/state","changes"):
        hashes.update(r["sha"] for r in lines(Path("examples")/path/"scores.jsonl"))
    pics={r[0]:r[1] for r in lines(Path("examples/sealed/prior.jsonl"))}
    pics.update({r["image"]:r["sha256"] for r in lines(Path("examples/sealed/image.jsonl"))})
    check(len(hashes)==2658 and len(pics)==1000,"Incomplete provenance")
    return hashes,pics


def validate(fit,plan,video,images):
    old,pics=hist()
    for k,d in plan["code"].items():
        check(fingerprint(Path(__file__).with_name(k+".py"))==d,"Changed algorithm: "+k)
    check(fingerprint(Path("docs/27-protocol.md"))==plan["protocol"],"Protocol changed")
    check(plan["model"]==fit["model"] and plan["gate"]==fit["digest"],"Fit mismatch")
    check(all(plan["code"].get(k)==d for k,d in fit["code"].items()),"Training code changed")
    h=fit["history"]
    check(len(h)==len({x["sha"] for x in h})==len({x["source"] for x in h})==320,"Overlapping training sources")
    check({x["sha"] for x in h}<=old,"Unexpected fit input")
    for phase,n in (("fit",64),("dev",16)):
        check(all(sum(x["phase"]==phase and x["task"]==k for x in h)==n for k in range(4)),"Split")
    check(fit["threshold"]==float(np.median([r["entropy"] for r in h if r["phase"]=="fit"])),"Cutoff")
    check([c["epoch"] for c in fit["curve"]]==list(range(5)) and
          min(fit["curve"][1:],key=lambda c:c["development_loss"])["epoch"]==fit["chosen"],"Checkpoint")
    check(len(video)==len({r["sha"] for r in video})==len({r["frames"] for r in video})==N_VIDEO,"Repeated test video")
    check(not (old & {r["sha"] for r in video}),"Video leakage")
    check(plan["sources"]==[r["source"] for r in video]==sorted(set(plan["sources"])),"Resampled clips")
    check(sum(len(r["answers"]) for r in video)==470,"Missing questions")
    for r in video:
        check(3<=len(r["answers"])<=4 and len({a["qid"] for a in r["answers"]})==len(r["answers"]),"Duplicate question")
        for a in r["answers"]:
            check(set(a["scores"])==set(VIDEO) and a["label"] in range(3),"Methods or label")
            check(all(len(x)==3 and np.isfinite(x).all() for x in a["scores"].values()),"Scores")
            check(set(a["sets"])=={"144","176","208"} and len(set(a["sets"].values()))==3,"Missing budget")
            check(0<=a["entropy"]<=1 and a["budget"]==(208 if a["entropy"]>=fit["threshold"] else 144),"Budget rule")
            check(0<=a["gate"][0]<=176 and 0<=a["gate"][1]<=.75,"Gate")
    check(len(images)==len({r["sha"] for r in images})==len({r["source"] for r in images})==N_IMAGE,"Duplicate images")
    check(not (set(pics.values())&{r["sha"] for r in images}) and
          not ({key(i) for i in pics}&{r["source"] for r in images}),"Image leakage")
    check(len({a["qid"] for r in images for a in r["answers"]})==96,"Missing image questions")
    for r in images:
        check(len(r["answers"])==2,"Expected paired image questions")
        for a in r["answers"]:
            check(64<=a["k"]<=320 and 0<=a["gate"][0]<=a["k"],"Image budget")
            check(set(a["correct"])==set(a["output"])==set(BASE),"Image methods")
            check(set(a["correct"].values())<={0,1},"Bad image grading")
            for k in BASE:
                for m in BASE:
                    if a["output"][k]==a["output"][m]:
                        check(a["correct"][k]==a["correct"][m],"Inconsistent grade")


def paired(flags,counts):
    """Resample sources together. Each question has equal weight in the primary estimate."""
    counts=np.array(counts,dtype=int)
    diff=np.array(flags,dtype=float)
    check(len(diff)==counts.sum() and counts.min()>0,"Bad resampling unit")
    grouped=np.add.reduceat(diff,np.r_[0,counts.cumsum()[:-1]],axis=0)
    rng=np.random.default_rng(SEED)
    draws=[]
    for _ in range(20):
        ix=rng.integers(len(counts),size=(500,len(counts)))
        draws.append(grouped[ix].sum(axis=1)/counts[ix].sum(axis=1)[:,None]*100)
    ci=np.percentile(np.concatenate(draws),[2.5,97.5],axis=0).T
    return ci.round(4).tolist()


def evaluate(records,image=False):
    items=[a for r in records for a in r["answers"]]
    counts=np.array([len(r["answers"]) for r in records])
    methods=list(BASE if image else VIDEO)
    if image:
        scores={k:np.array([x["correct"][k] for x in items]) for k in methods}
        pred={k:np.array([x["output"][k] for x in items]) for k in methods}
    else:
        pred={k:np.array([np.argmax(x["scores"][k]) for x in items]) for k in methods}
        higher=np.array([a["budget"]==208 for a in items])
        for m in ("drop","learned"):
            pred[m+"_dynamic"]=np.where(higher,pred[m+"208"],pred[m+"144"])
        truth=np.array([a["label"] for a in items])
        scores={k:(v==truth).astype(int) for k,v in pred.items()}
    def summary(k):
        group=np.add.reduceat(scores[k],np.r_[0,counts.cumsum()[:-1]])/counts
        return dict(correct=int(scores[k].sum()),pct=round(100*float(scores[k].mean()),4),
                    macro_pct=round(100*float(group.mean()),4))
    result=dict(n=len(items),sources=len(records),scores={k:summary(k) for k in scores},
                mean_k=round(float(np.mean([a["k"] for a in items])),4) if image else 176,
                gate_mean=round(float(np.mean([a["gate"][1] for a in items])),6),
                mean_receivers=round(float(np.mean([a["gate"][0] for a in items])),3))
    pairs=[("learned",k) for k in BASE if k!="learned"]
    if not image:
        pairs += [("learned"+b,"drop"+b) for b in ("144","208","_dynamic")]
        pairs += [("learned_dynamic","learned")]
    effects={}
    deltas=[]
    for new,base in pairs:
        d=scores[new]-scores[base]
        deltas.append(d)
        effects[new+"-"+base]=dict(gain=int((d>0).sum()),loss=int((d<0).sum()),
                                   changed=int((pred[new]!=pred[base]).sum()),
                                   pp=round(float(d.mean()*100),4))
    if not image:
        # Retrospective coverage only. This uses references and is not a predictor.
        existing=scores["drop"] | scores["legacy"] | scores["constant"]
        union=existing | scores["learned"]
        full_only=(scores["full"]==1)&(scores["drop"]==0)
        result["coverage"]=dict(
            any_fixed=int(union.sum()),without_learned=int(existing.sum()),
            recoverable=int((union-scores["drop"]).sum()),full_only_vs_drop=int(full_only.sum()),
            missed_by_all=int((full_only & (union==0)).sum()),
            min_gain_items=int(np.ceil(.02*len(items))))
        prop=float(higher.mean())
        expected=(1-prop)*scores["learned144"]+prop*scores["learned208"]
        deltas.append(scores["learned_dynamic"]-expected)
        result["routing"]=dict(high=int(higher.sum()),mean_k=round(144+64*prop,4),
                               random_expected_hits=round(float(expected.sum()),4),
                               random_expected_pct=round(100*float(expected.mean()),4))
        effects["dynamic-expected"]=dict(pp=round(float(deltas[-1].mean()*100),4))
    for row,ci in zip(effects.values(),paired(np.column_stack(deltas),counts),strict=True):
        row["ci"]=ci
    result["paired"]=effects
    return result


def speed(trials,video):
    check(len(trials)==15 and [r["sha"] for r in trials]==[r["sha"] for r in video[:15]],"Timing sample")
    x=np.asarray([[[s[k] for k in TIMED] for s in r["trials"]] for r in trials])
    check(x.shape==(15,3,5) and np.isfinite(x).all() and x.min()>0,"Bad times")
    typical=np.median(x,axis=1)
    return dict(ms=dict(zip(TIMED,np.median(typical,axis=0).round(3).tolist())),
                paired_change_pct={n+"-"+b:round(float(100*np.median(typical[:,j]/typical[:,i]-1)),3)
                                   for j,n in enumerate(TIMED) if j>=3 for i,b in enumerate(TIMED[:3])},
                per_clip=typical.round(3).tolist())


def compute(fit,plan,video,images,trials):
    validate(fit,plan,video,images)
    v=evaluate(video)
    im=evaluate(images,True)
    perf=speed(trials,video)
    p=v["paired"]
    passed=(p["learned-drop"]["pp"]>=2 and all(p["learned-"+m]["ci"][0]>0
                for m in ("drop","legacy","constant")) and perf["paired_change_pct"]["learned-legacy"]<=5)
    return dict(video=v,images=im,speed=perf,adopt=passed,routing_supported=p["dynamic-expected"]["ci"][0]>0)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--build",action="store_true")
    if p.parse_args().build:
        fit,plan=load(OUT/"fit.json"),load(OUT/"freeze.json")
        video,images,trials=([load(OUT/folder/f"{i}.json") for i in range(n)]
                             for folder,n in (("eval",128),("images",48),("times",15)))
        summary=compute(fit,plan,video,images,trials)
        for name,v in (("summary",summary),("fit",fit),("plan",plan),("times",trials)):
            dump(PUBLIC/(name+".json"),v)
        for name in ("audit.json","diagnostic.json"):
            dump(PUBLIC/name,load(OUT/name))
        for name,v in (("videos",video),("images",images)):
            (PUBLIC/(name+".jsonl")).write_text("".join(json.dumps(x,sort_keys=True,allow_nan=False)+"\n" for x in v),"utf8")
    data=compute(load(PUBLIC/"fit.json"),load(PUBLIC/"plan.json"),lines(PUBLIC/"videos.jsonl"),
                 lines(PUBLIC/"images.jsonl"),load(PUBLIC/"times.json"))
    check(data==load(PUBLIC/"summary.json"),"Summary not reproducible")
    # These observations require original inputs or the checkpoint to regenerate.
    # With numeric records only, verify internal consistency and the chosen epoch.
    audit=load(PUBLIC/"audit.json")
    check(audit["answers_checked"] and [audit[k] for k in ("historical_video_files","prior_images",
          "historical_labels","image_sources","video_sources","video_items")]==[2658,1000,320,48,128,470],
          "Unexpected input audit")
    diag=load(PUBLIC/"diagnostic.json")
    fit=load(PUBLIC/"fit.json")
    check(diag["fit"]["n"]==256 and diag["dev"]["n"]==64,"Diagnostic split")
    for method,i in [("constant",0),("learned",fit["chosen"])]:
        v=diag["dev"]["results"][method]
        check(v["correct"]==fit["curve"][i]["correct"] and
              abs(v["loss"]-fit["curve"][i]["development_loss"])<1e-5,"Development mismatch")
    print("Verified 320 historical sources, 470 video questions, 96 image questions, 225 timed calls.")
    for k in ("video","images"):
        print(k,data[k]["paired"]["learned-drop"])
    print("Adopt:",data["adopt"],"routing:",data["routing_supported"])


if __name__=="__main__":
    main()
