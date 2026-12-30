"""Independent integrity and descriptive audit after the single R29 confirmation."""
from pathlib import Path
from collections import Counter
import argparse
import numpy as np
from .r29_data import PUBLIC,ROOT,OUT,SIZES,check,load,lines,dump
from .r29_study import descriptor
from .r29_fit import digest
from .temporal_data import fingerprint


def audit(local=False,root=PUBLIC):
    plan=load(root/"plan.json")
    train=load(root/"training.json")
    stamps=fingerprint(root/"plan.json")
    check(stamps=="6bd759b077ee688e25ca6bfd5148d0d076c34741e38aee19efe911cbb10bc185","Original plan")
    if local:
        with np.load(OUT/"private.npz",allow_pickle=False) as w:
            check(digest(w)==train["digest"],"Wrong scoring head")
    video=lines(root/"video.jsonl")
    all_ids,seen,menus=set(),set(),set()
    for k,n in SIZES.items():
        parts=plan["inputs"][k]
        check(len(parts)==n,"Source counts")
        if local:
            p=ROOT/(k+".json")
            check(fingerprint(p)==plan["manifest"][k],"Local input")
            inputs=load(p)
            j=0
        for i,(uid,h,s,tags) in enumerate(parts):
            check(uid not in all_ids,"Repeated ID")
            all_ids.add(uid)
            if local:
                qs=inputs[i]["questions"]
                check(tags==[descriptor(q) for q in qs],"Prompt hash")
                if k=="test":
                    assert_local=load(OUT/k/f"{i}.json")
                    check(assert_local==video[i],"Archived answers")
                    check([q["answer_id"] for q in qs]==[a["label"] for a in video[i]["answers"]],"Label match")
                else:
                    with np.load(OUT/k/f"{i}.npz",allow_pickle=False) as f:
                        check([str(f["sha"]),str(f["frames"])]==[h,s],"Cache match")
                    if k=="dev":
                        check([q["answer_id"] for q in qs]==train["labels"][j:j+len(qs)],"Dev labels")
                    j+=len(qs)
            if k!="test":
                seen.update(d[0] for d in tags)
                menus.update(d[1] for d in tags)
    def pred(a,k):
        return max(range(3),key=a["scores"][k].__getitem__)
    table=Counter()
    for row,item in zip(video,plan["inputs"]["test"],strict=True):
        for a,t in zip(row["answers"],item[3],strict=True):
            y=a["label"]
            x,z=pred(a,"retain"),pred(a,"correct")
            table.update({"n":1,"r28":int(x==y),"r29":int(z==y),"gain":int(x!=y==z),
                          "loss":int(x==y!=z),"both_wrong":int(x!=y!=z),"both_right":int(x==y==z),
                          "same_menu":int(t[1] in menus),"seen":int(t[0] in seen),
                          "unseen":int(t[0] not in seen),"same_error":int(x==z!=y)})
    check(table["r29"]-table["r28"]==table["gain"]-table["loss"],"Paired differences")
    check(sum(table[k] for k in ("gain","loss","both_wrong","both_right"))==table["n"],"Four cells")
    p=load(root/"summary.json")
    result=p["test"]["paired"]["correct-retain"]
    check(table["r29"]==p["test"]["stats"]["correct"]["hits"] and table["r28"]==
          p["test"]["stats"]["retain"]["hits"] and all(table[k]==result[k] for k in ("gain","loss")),"Scores")
    check(p["eligible"] and not p["evidence"],"Archived decision")
    return dict(table)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--local",action="store_true")
    print(audit(p.parse_args().local))
