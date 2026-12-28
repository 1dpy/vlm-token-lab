"""Replay attribute scoring, contrast ablations and bootstrap by photograph."""
from collections import Counter,defaultdict
import json
from pathlib import Path

from .attribute_data import OUT,DEST,EXTRA
from .attribute_study import previous, tasks, prompt
from .attributes import description
from .zoom import candidates, select
from .grounding import iou
from .instances import area
from .moment_results import compare
from .verify_crop import prefer_local,conflict

ROOT=Path("examples/attribute")


def build(confirm=False):
    dest,out=(EXTRA,OUT/"confirm") if confirm else (DEST,OUT)
    base={}
    checks={(r["image"],r["index"]):r["scores"] for r in previous(out/"layout.jsonl")}
    for k in ("color","qwen"):
        for b in previous(out/(k+".jsonl")):
            base[b["image"],b["prompt"]]=b["box"]
    data=[]
    for r,a in zip(tasks(dest),previous(out/"views.jsonl"),strict=True):
        assert r["image"]==a["image"]
        items=[]
        for item,obs in zip(r["items"],a["observed"],strict=True):
            old=base[r["image"],prompt(r,item)]
            items.append(dict(**item,old=old,observed=obs,checks=checks.get((r["image"],len(items)))))
        data.append(dict(r,pools=a["pools"],items=items))
    return data


def trials(rows):
    for row in rows:
        for j,item in enumerate(row["items"]):
            desc=description(prompt(row,item))
            assert desc.noun.phrase==row["noun"]
            outputs={"previous":item["old"]}
            obs=item["observed"]
            for mode,ranked in obs.items():
                assert [(a["confidence"],a["box"]) for a in ranked]==candidates(row["pools"],mode=="zoom")
            variants=dict(noun=obs["global"],global_cues=select(obs["global"],desc),
                          zoom=select(obs["zoom"],desc),
                          no_hue=select([dict(t,color=0.) for t in obs["zoom"]],desc))
            for k,choices in variants.items():
                outputs[k]=choices[0]["box"] if choices and choices[0]["confidence"]>=.17 else None
            check=item.get("checks")
            if check:
                assert len(check)==2 and conflict(outputs["previous"],outputs["zoom"])
            outputs["auto"]=outputs["zoom"] if not desc.activity and prefer_local(check) else outputs["previous"] or outputs["zoom"]
            yield dict(image=row["image"],group=row["group"],split=row["split"],index=j,
                       checks=check,
                       ref=item["ref"],boxes=outputs,small=area(item["ref"])<.02,
                       query=prompt(row,item),views=[v["window"] for v in row["pools"]["views"]])


def summarize(data):
    def overlap(rec,k):
        b=rec["boxes"][k]
        return iou(rec["ref"],b) if b else 0.
    keys=list(data[0]["boxes"])
    wins={k:[int(overlap(row,k)>=.5) for row in data] for k in keys}
    paired={}
    for k in keys:
        if k=="zoom":
            continue
        grouped=defaultdict(list)
        diffs=[]
        for row,a,b in zip(data,wins["zoom"],wins[k],strict=True):
            grouped[row["image"]].append(a-b)
            diffs.append(a-b)
        paired[k]=dict(gain=diffs.count(1),loss=diffs.count(-1),
                       **compare([(sum(values),len(values)) for values in grouped.values()]))
    diffs=defaultdict(list)
    for row,now,before in zip(data,wins["auto"],wins["previous"],strict=True):
        diffs[row["image"]].append(now-before)
    automatic=dict(gain=sum(s.count(1) for s in diffs.values()),loss=sum(s.count(-1) for s in diffs.values()),
                   **compare([(sum(s),len(s)) for s in diffs.values()]))
    return dict(n=len(data),images=len({r["image"] for r in data}),auto_vs_previous=automatic,
                hits={k:sum(wins[k]) for k in keys},
                mean_iou={k:round(sum(overlap(r,k) for r in data)/len(data),4) for k in keys},
                missing={k:sum(r["boxes"][k] is None for r in data) for k in keys},zoom_vs=paired)


def results(rows,confirm=False):
    assert len(rows)==len(set(r["image"] for r in rows))==(48 if confirm else 114)
    data=list(trials(rows))
    dev=[r for r in data if r["split"]=="dev"]
    hold=[r for r in data if r["split"]==("confirm" if confirm else "hold")]
    if confirm:
        assert not dev and len(hold)==len(data)
        assert Counter(r["group"] for r in rows)=={"color":16,"cloth":16,"action":16}
        assert not ({r["image"] for r in rows}&{r["image"] for r in previous(ROOT/"records.jsonl")})
    else:
        assert len(dev)==30 and len(hold)==163
        assert Counter(r["group"] for r in hold)=={"color":64,"cloth":64,"action":35}
    assert not ({r["image"] for r in hold} & {r["image"] for r in previous(Path("examples/instances/hold.jsonl"))})
    pairs=defaultdict(list)
    for r in hold:
        pairs[r["image"]].append(r)
    dual=[v for v in pairs.values() if len(v)==2]
    both={k:sum(all(t["boxes"][k] and iou(t["boxes"][k],t["ref"])>=.5 for t in pair) for pair in dual)
          for k in hold[0]["boxes"]}
    assert all(bool(r["checks"])==conflict(r["boxes"]["previous"],r["boxes"]["zoom"]) for r in data)
    extra=[r for r in hold if r["checks"]]
    recovered=sum(max(iou(t["boxes"][k],t["ref"]) for k in ("zoom","previous"))>=.5>iou(t["boxes"]["auto"],t["ref"]) for t in extra)
    return dict(dev=summarize(dev) if dev else None,test=summarize(hold),small=summarize([r for r in hold if r["small"]]),
                second=dict(shown=len(extra),additional=recovered,switched=sum(t["group"]!="action" and prefer_local(t["checks"]) for t in extra)),
                both=dict(images=len(dual),hits=both),
                viewing=sum(len(r["pools"]["views"]) for r in rows if r["split"]!="dev"),
                **{k:summarize([r for r in hold if r["group"]==k]) for k in ("color","cloth","action")})


def main():
    import sys
    confirm="--confirm" in sys.argv
    records=ROOT/("confirm.jsonl" if confirm else "records.jsonl")
    summary=ROOT/("confirm-summary.json" if confirm else "summary.json")
    if "--build" in sys.argv:
        data=build(confirm)
        stats=results(data,confirm)
        ROOT.mkdir(exist_ok=True,parents=True)
        records.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in data),encoding="utf8")
        summary.write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
    else:
        stats=results(previous(records),confirm)
        assert stats==json.loads(summary.read_bytes())
    for k,v in stats.items():
        if isinstance(v,dict) and "auto_vs_previous" in v:
            print(k,v["hits"],"auto vs previous",v["auto_vs_previous"])
        else:
            print(k,v)


if __name__=="__main__":
    main()
