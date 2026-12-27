"""Audit experiment 14 from numeric archives alone. Group correlated questions by media."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

ARCHIVE = Path("examples/refine")
SEED = 20270104


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def save(path, obj):
    data = json.dumps(obj, ensure_ascii=False, separators=(",",":"), allow_nan=False).encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(gzip.compress(data,mtime=0) if path.suffix==".gz" else data)


def signature(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def archive(folder):
    meta = read(folder/"design.json")
    for file, digest in meta["refine"].items():
        check(signature(Path(__file__).with_name(file))==digest, "Code changed: "+file)
    packed = folder/"records.json.gz"
    records = read(packed) if packed.is_file() else [read(p) for p in sorted(folder.glob("source-*.json"))]
    return meta, records, read(folder/"timing.json")


def interval(values):
    return [round(float(x),5) for x in np.percentile(values,[2.5,97.5])]


def compare(groups, a, b):
    changes = [np.array([int(row[a]["correct"])-int(row[b]["correct"]) for row in group])
               for group in groups]
    count = np.array([len(g) for g in groups])
    diff = np.array([v.sum() for v in changes])
    draw = np.random.default_rng(SEED).integers(len(groups),size=(10000,len(groups)))
    delta = 100*diff[draw].sum(1)/count[draw].sum(1)
    return dict(gain=int(sum((v>0).sum() for v in changes)), loss=int(sum((v<0).sum() for v in changes)),
                pp=round(float(100*diff.sum()/count.sum()),5), ci=interval(delta))


def timing(measurements, cases, modes, rounds, video):
    key, metric = ("source","ms") if video else ("qid","ttft")
    lookup = {}
    for row in measurements:
        mode, i, j = row["mode"], row[key], row["trial"]
        tag = mode,i,j
        check(tag not in lookup and 0<=j<rounds and mode in modes and i in cases, "Trial mismatch")
        ref = cases[i][mode]
        check(0<row[metric]<30000 and 0<row["mib"]<8192, "Timing range")
        if video:
            check(not row["build"] and not row["fallback"] and row["logits"]==ref["logits"]
                  and row["pred"]==ref["pred"], "Graph, fallback or logit mismatch")
            check(all(row[k]>=0 for k in ("prepare","mix","answer")) and
                  abs(row["prepare"]+row["mix"]+row["answer"]-row["ms"])<1e-6, "Stage mismatch")
            check(row["k"]==ref["k"],"Trial budget changed")
        else:
            check(ref["ids"]==row["ids"], "Generated sequence changed")
        lookup[tag] = row
    check(len(lookup)==len(cases)*len(modes)*rounds, "Missing measurements")
    summary = {}
    for mode in modes:
        part = [r for r in measurements if r["mode"]==mode]
        keys = [metric,"prepare","mix","answer"] if video else [metric]
        result = {k:round(float(np.median([r[k] for r in part])),5) for k in keys}
        result["mib"] = round(max(r["mib"] for r in part),3)
        result["p90"] = round(float(np.percentile([r[metric] for r in part],90)),5)
        for other in (["full","quick","project"] if video else ["full","fusion"]):
            ratios = [np.median([lookup[mode,i,j][metric]/lookup[other,i,j][metric]
                                 for j in range(rounds)]) for i in cases]
            draws = np.random.default_rng(SEED).choice(ratios,size=(10000,len(ratios)))
            result[other] = dict(ratio=round(float(np.median(ratios)),6),
                                 ci=interval(np.median(draws,axis=1)), faster=int(np.sum(np.array(ratios)<1)),
                                 by_source=[round(float(x),6) for x in ratios])
        summary[mode] = result
    return summary


def totals(groups, contrasts):
    rows = [r for g in groups for r in g]
    score = {}
    for m in rows[0]:
        check(all(type(r[m]["correct"])==bool for r in rows),"Invalid grade")
        score[m] = dict(correct=sum(r[m]["correct"] for r in rows),
                        k=round(float(np.mean([r[m]["k"] for r in rows])),4),
                        all=sum(all(r[m]["correct"] for r in g) for g in groups))
    return dict(n=len(rows), sources=len(groups), methods=score,
                comparisons={a+"-"+b:compare(groups,a,b) for a,b in contrasts})


def images(data):
    meta, record, ms = data
    path = Path("examples/gqa/records.json")
    check(meta["base"]==signature(path) and meta["depth"]==16 and len(record)==128, "Image basis")
    groups, cases = [], {}
    for i,(src,base) in enumerate(zip(record,read(path),strict=True)):
        check(src["image"]==base["image"] and len(src["rows"])==2, "Image mismatch")
        group = []
        for x,y in zip(src["rows"],base["rows"],strict=True):
            check(x["qid"]==y["qid"] and set(x["results"])=={"late","late_drop"},"Question mismatch")
            row = {m:y["results"][m] for m in ("full","adaptive","fusion")}
            row.update(x["results"])
            for m,a in row.items():
                a["k"] = a["count"]
                check(a["k"]==(576 if m=="full" else row["fusion"]["count"]) and
                      1<=len(a["ids"])<=6, "Budget or length")
            check(row["late"]["fused"]==row["fusion"]["fused"] and not row["late_drop"]["fused"],
                  "Image fusion mismatch")
            group.append(row)
            if i<4:
                cases[x["qid"]] = row
        groups.append(group)
    out = totals(groups,[("late","fusion"),("late","full"),("late","late_drop"),
                         ("fusion","adaptive"),("late_drop","adaptive")])
    out["changed_ids"] = sum(row["late"]["ids"]!=row["late_drop"]["ids"] for g in groups for row in g)
    out["timing"] = timing(ms,cases,["full","fusion","late"],3,False)
    return out


def videos(early, last):
    first, raw, warm = early
    meta, records, ms = last
    folder = Path("examples/temporal/fresh")
    check(meta["inputs"]==first["inputs"]==read(folder/"design.json")["inputs"]
          and len(records)==120 and meta["budget"]==first["budget"]==176, "Video basis")
    groups, cases = [], {}
    for i,(a,b,c) in enumerate(zip(read(folder/"records.json.gz"),raw,records,strict=True)):
        check(a["source"]==b["source"]==c["source"], "Video mismatch")
        group = []
        for old, one, opt in zip(a["rows"],b["rows"],c["rows"],strict=True):
            kept = one["kept"]
            check(len(kept)==176 and kept==sorted(set(kept)) and {k//64 for k in kept}==set(range(8)),
                  "Invalid selection")
            seen = set()
            for u,v,w in one["links"]:
                check(0<=u<512 and u not in kept and v in kept and u not in seen and .59999<=w<=1.0001
                      and max(abs(u//64-v//64),abs(u%64//8-v%64//8),abs(u%8-v%8))==1,"Link mismatch")
                seen.add(u)
            check(opt["verified"] and all(one[k]==opt[k] for k in ("correct","logits","pred")),
                  "Sparse replay changed")
            row = dict(full=dict(**old["modes"]["full"],k=512),
                       project=dict(**old["modes"]["project"],k=len(old["kept"])),
                       fixed=opt["fixed"], quick=dict(**one,k=176), local=dict(**opt,k=176))
            check(row["fixed"]["k"]==176, "Fixed control budget")
            for m,r in row.items():
                check(np.isfinite(r["logits"]).all() and len(r["logits"])==len(row["full"]["logits"]) and
                      r["pred"]=="ABCD"[int(np.argmax(r["logits"]))], "Invalid winner")
                check(all((other["correct"]==r["correct"]) if other["pred"]==r["pred"] else
                          not (other["correct"] and r["correct"]) for other in row.values()),"Grade conflict")
            group.append(row)
        groups.append(group)
        if i<12:
            cases[a["source"]] = group[0]
    out = totals(groups,[("local","full"),("local","project"),("local","fixed"),("fixed","project")])
    check(out["n"]==500, "Question count")
    out["initial"] = timing(warm,cases,["full","project","quick"],6,True)
    out["timing"] = timing(ms,cases,["full","project","quick","local"],8,True)
    return out


def holdout(root):
    folder = root/"hold"
    meta = read(folder/"design.json")
    for f,sha in meta["refine"].items():
        check(signature(Path(__file__).with_name(f))==sha,"Holdout code changed")
    records = (read(folder/"records.json.gz") if (folder/"records.json.gz").exists()
               else [read(p) for p in sorted(folder.glob("source-*.json"))])
    prior = {p["image"] for p in read(Path("examples/gqa/records.json"))}
    ids = {p["image"] for p in records}
    check(len(ids)==len(records)==32 and not ids&prior and meta["depth"]==16, "Holdout inputs")
    groups = []
    for p,item in zip(records,meta["inputs"],strict=True):
        check(p["image"]==item["image"] and [x["qid"] for x in p["rows"]]==item["qids"]
              and len(p["rows"])==2, "Unexpected holdout question")
        group = []
        for x in p["rows"]:
            row = x["results"]
            check(row["late"]["kept"]==row["fusion"]["kept"] and
                  row["late"]["fused"]==row["fusion"]["fused"], "Changed holdout policy")
            for m,y in row.items():
                y["k"]=y["count"]
                check(y["k"]==(576 if m=="full" else len(set(y["kept"]))) and
                      1<=len(y["ids"])<=6, "Changed holdout length")
            group.append(row)
        groups.append(group)
    if root!=ARCHIVE:
        save(ARCHIVE/"hold/design.json",meta)
        save(ARCHIVE/"hold/records.json.gz",records)
    return totals(groups,[("late","full"),("late","fusion")])


def position_check(meta_records, fresh):
    from .benchmark import clean
    pairs = read(Path("data/gqa/refine/pairs.json" if fresh else "data/gqa/pairs.json"))
    if not fresh:
        pairs = [p for p in pairs if p["split"]=="test"]
    ids = []
    for p,r in zip(pairs,meta_records,strict=True):
        check(p["image"]==r["image"],"Bad source")
        for q,x in zip(p["items"],r["rows"],strict=True):
            check(q["qid"]==x["qid"],"Bad ID")
            for y in x["results"].values():
                check((clean(y["prediction"])==clean(q["answer"]))==y["correct"],"Incorrect grade")
            if q["answer"] in ("top","bottom","left","right"):
                ids.append(q["qid"])
    return ids


def positions(raw, ids, fresh):
    prior = raw if fresh else read(Path("examples/gqa/records.json"))
    groups = [[{**a["results"],**b["results"]} for a,b in zip(x["rows"],y["rows"],strict=True)
               if a["qid"] in ids] for x,y in zip(prior,raw,strict=True)]
    groups = [g for g in groups if g]
    check(sum(map(len,groups))==len(set(ids))==len(ids),"Position count")
    return dict(n=len(ids),**{k:sum(r[k]["correct"] for g in groups for r in g)
                             for k in ("full","fusion","late")})


def main(pack=False):
    root = Path("runs/refine") if pack else ARCHIVE
    data = {f:archive(root/f) for f in ("image","video","local")}
    summary = dict(image=images(data["image"]),video=videos(data["video"],data["local"]),
                   hold=holdout(root))
    for mode,raw in (("image",data["image"][1]),("hold",read(ARCHIVE/"hold/records.json.gz"))):
        path = ARCHIVE/mode/"position_ids.json"
        if pack:
            save(path,position_check(raw,mode=="hold"))
        summary[mode]["position"] = positions(raw,read(path),mode=="hold")
    if pack:
        for f,(design,records,speed) in data.items():
            for name,obj in (("design.json",design),("records.json.gz",records),("timing.json",speed)):
                save(ARCHIVE/f/name,obj)
        save(ARCHIVE/"summary.json",summary)
    else:
        check(summary==read(ARCHIVE/"summary.json"), "Summary mismatch")
    print("Checked 256+64 image and 500 video questions, 672 timings across three paired runs.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack",action="store_true")
    main(parser.parse_args().pack)
