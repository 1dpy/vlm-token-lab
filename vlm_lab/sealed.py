"""Locked external check. Select by media identifiers before scoring, never resplit after results."""
import hashlib
import json
from pathlib import Path

ROOT=Path("data/gqa")
SETS=("pairs","detail/fit","detail/hold","fusion/pairs","refine/pairs","instances/queries","attribute/queries",
      "attribute-confirm/queries","actions/queries","actions-check/queries","actions-rank/queries")
HERE=ROOT/"final"
OUT=Path("runs/sealed")
PUBLIC=Path("examples/sealed")
N=48
METHODS=("full","early","late","drop","k144","k288")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def prior():
    rows=[r for k in SETS for r in read(ROOT/(k+".json"))]
    by={r["image"]:r for r in rows}
    assert len(rows)==970 and len(by)==952
    assert all(r["sha256"]==by[r["image"]]["sha256"] for r in rows)
    return list(by.values())


def data():
    from .gqa import make_pairs
    from .group_hold import fetch
    used={p["image"] for p in prior()}
    pool=make_pairs(read(ROOT/"val_balanced_questions.json"),read(ROOT/"val_sceneGraphs.json"),1200)
    pairs=sorted((p for p in pool if p["image"] not in used),
                 key=lambda p:digest(("locked-gqa-v1/"+p["image"]).encode()))[:N]
    assert len(pairs)==N
    if (HERE/"queries.json").exists():
        assert [p["image"] for p in pairs]==[p["image"] for p in read(HERE/"queries.json")]
    fetch(pairs,HERE)


def run():
    from dataclasses import replace
    import torch,transformers
    from PIL import Image
    from .delayed import delayed,CUT
    from .llava import Runner
    from .policy import Policy
    from .benchmark import clean
    torch.set_num_threads(4)
    cfg=Policy(**read(Path("examples/gqa/design.json"))["config"])
    pairs=read(HERE/"queries.json")
    assert CUT==16 and cfg.depth==4 and len(pairs)==N
    assert len({p["image"] for p in pairs+prior()})==952+N
    assert len({p["sha256"] for p in pairs})==N
    assert not ({p["sha256"] for p in pairs}&{p["sha256"] for p in prior()})
    OUT.mkdir(parents=True,exist_ok=True)
    meta=dict(torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
              config=vars(cfg),methods=list(METHODS),cut=CUT,manifest=digest((HERE/"queries.json").read_bytes()),
              code={f:digest(Path(__file__).with_name(f+".py").read_bytes().replace(b"\r\n",b"\n"))
                    for f in ("policy","llava","delayed","sealed")})
    path=OUT/"design.json"
    if path.exists():
        assert read(path)==meta
    path.write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
    runner=None
    for i,p in enumerate(pairs):
        path=OUT/f"{i:03}.json"
        if path.exists():
            assert read(path)["image"]==p["image"]
            continue
        src=HERE/(p["image"]+".jpg")
        assert digest(src.read_bytes())==p["sha256"]
        with Image.open(src) as f:
            im=f.convert("RGB")
        if runner is None:
            runner=Runner()
        rows=[]
        for j,item in enumerate(p["items"]):
            q=item["question"]
            values={}
            offset=(2*i+j)%len(METHODS)
            for m in METHODS[offset:]+METHODS[:offset]:
                if m=="full":
                    a=runner.run(im,q)
                elif m=="early":
                    a=runner.run(im,q,"fusion",cfg)
                else:
                    policy=replace(cfg,minimum=int(m[1:]),maximum=int(m[1:])) if m.startswith("k") else cfg
                    a=delayed(runner,im,q,policy,fuse=m!="drop")
                values[m]={k:a[k] for k in ("count","ttft","mib","ids")}
                values[m]["hit"]=int(clean(a["prediction"])==clean(item["answer"]))
                if m!="full":
                    values[m]["positions"]=digest(json.dumps(a["kept"]).encode())
            assert len({values[k]["positions"] for k in ("early","late","drop")})==1
            rows.append(dict(qid=item["qid"],values=values))
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(image=p["image"],sha256=p["sha256"],rows=rows)),encoding="utf8")
        tmp.replace(path)
        print("checked",i+1,N,flush=True)


if __name__=="__main__":
    import sys
    if "--data" in sys.argv:
        data()
    else:
        run()
