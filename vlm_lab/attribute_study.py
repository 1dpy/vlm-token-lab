"""Cache detection and crop evidence without sending references to the models."""
import hashlib
import json

from .attribute_data import DEST,OUT,read
from .attributes import description
from .grounding import Grounder,target
from .instances import resolve
from .question_frames import Matcher
from .studio_io import decode_image
from .zoom import candidates,measure,proposals


def prompt(row,item):
    return item["cue"]+"的"+row["word"]+"在哪里？"


def tasks(dest=DEST):
    return read(dest/"queries.json")


def image(key,dest=DEST):
    return decode_image((dest/(key+".jpg")).read_bytes())


def previous(path):
    return list(map(json.loads,path.read_bytes().splitlines())) if path.exists() else []


def observe(dest=DEST,out=OUT):
    rows=tasks(dest)
    path=out/"views.jsonl"
    done=previous(path)
    assert [r["image"] for r in done]==[r["image"] for r in rows[:len(done)]]
    if len(done)==len(rows):
        return
    tiny=Grounder()
    matcher=Matcher()
    words={}
    with path.open("a",encoding="utf8") as f:
        for i,r in enumerate(rows[len(done):],len(done)+1):
            key=r["image"]
            assert hashlib.sha256((dest/(key+".jpg")).read_bytes()).hexdigest()==r["sha256"]
            im=image(key,dest)
            requests=[description(prompt(r,v)) for v in r["items"]]
            assert all(t.noun.phrase==r["noun"] for t in requests)
            pools=proposals(tiny,im,requests[0].noun)
            cache=dict(words=words)
            observed=[]
            for desc in requests:
                values={}
                for method in ("global","zoom"):
                    items=candidates(pools,zoom=method=="zoom")
                    values[method]=measure(im,items,desc,matcher,cache)
                observed.append(values)
            print(json.dumps(dict(image=key,pools=pools,observed=observed)),file=f,flush=True)
            print("views",i,len(rows),len(pools["views"]),flush=True)


def baseline(color,dest=DEST,out=OUT):
    jobs=[(r["image"],prompt(r,v)) for r in tasks(dest) if (r["group"]=="color")==color for v in r["items"]]
    path=out/("color.jsonl" if color else "qwen.jsonl")
    done=previous(path)
    assert [(r["image"],r["prompt"]) for r in done]==jobs[:len(done)]
    if len(done)==len(jobs):
        return
    if color:
        from .get_base import MODEL
        tiny,base=Grounder(),Grounder(model=MODEL)
    else:
        from .qwen_chat import QwenChat
        from .grounding_study import batch_boxes
        qwen=QwenChat()
    size=1 if color else 4
    with path.open("a",encoding="utf8") as f:
        for i in range(len(done),len(jobs),size):
            group=jobs[i:i+size]
            if color:
                key,q=group[0]
                im=image(key,dest)
                req=target(q)
                assert req.color
                matches=resolve(tiny.detect(im,req),base.detect(im,req),req)
                predictions=[matches[0]["box"] if matches else None]
            else:
                assert all(target(q) is None for _,q in group)
                predictions=batch_boxes(qwen,group,loader=lambda key:image(key,dest))
            for (key,q),b in zip(group,predictions,strict=True):
                print(json.dumps(dict(image=key,prompt=q,box=b)),file=f,flush=True)
            print(path.stem,i+len(group),len(jobs),flush=True)


if __name__=="__main__":
    import sys
    import torch
    from .attribute_data import EXTRA
    dest,out=(EXTRA,OUT/"confirm") if "--confirm" in sys.argv else (DEST,OUT)
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    with torch.inference_mode():
        mode=sys.argv[1]
        if mode=="views":
            observe(dest,out)
        elif mode in ("color","qwen"):
            baseline(mode=="color",dest,out)
        else:
            raise SystemExit("Use views, color or qwen")
