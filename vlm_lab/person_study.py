"""Collect model proposals without using target regions, recover on interruption."""
from pathlib import Path
import json
from .action_data import DEST,CHECK,FRESH
from .attribute_study import previous, tasks, baseline, image, prompt
from .attribute_data import DEST as OLD, EXTRA
from .attributes import description

OUT=Path("runs/person")
PUBLIC=Path("examples/person")


def groups(extra=False):
    if extra=="fresh":
        for row in tasks(FRESH):
            yield row,FRESH
    elif extra=="check":
        for row in tasks(CHECK):
            yield row,CHECK
    elif extra:
        for row in tasks(DEST):
            yield row,DEST
    else:
        for batch in (OLD,EXTRA):
            for row in tasks(batch):
                if row["group"]=="action":
                    yield row,batch


def observe(extra,device="cuda"):
    from .action_pose import Pose
    from .grounding import Grounder
    from .question_frames import Matcher
    from .person import observe_one
    from .zoom import proposals
    import hashlib
    path=OUT/("fresh.jsonl" if extra=="fresh" else "check.jsonl" if extra=="check" else "test.jsonl" if extra else "dev.jsonl")
    done=previous(path)
    cases=list(groups(extra))
    assert [v["image"] for v in done]==[r["image"] for r,_ in cases[:len(done)]]
    if len(done)==len(cases):
        return
    run=Pose(device)
    tiny=Grounder(device)
    match=Matcher(device)
    with path.open("a",encoding="utf8") as f:
        for j,(r,dest) in enumerate(cases[len(done):],len(done)+1):
            k=r["image"]
            assert hashlib.sha256((dest/(k+".jpg")).read_bytes()).hexdigest()==r["sha256"]
            frame=image(k,dest)
            people=run(frame)
            first=description(prompt(r,r["items"][0]))
            pools=proposals(tiny,frame,first.noun)
            cache={}
            obs=[observe_one(frame,description(prompt(r,item)),people,pools,tiny,match,cache) for item in r["items"]]
            print(json.dumps(dict(image=k,people=people,details=obs,device=device)),file=f,flush=True)
            print("frames",j,len(cases),k,len(people),flush=True)


if __name__=="__main__":
    import sys,torch
    torch.set_num_threads(8 if "--cpu" in sys.argv else 4)
    OUT.mkdir(exist_ok=True,parents=True)
    with torch.inference_mode():
        if sys.argv[1]=="baseline":
            baseline(False,DEST,OUT)
        elif sys.argv[1] in ("check","fresh"):
            split=sys.argv[1]
            (OUT/split).mkdir(exist_ok=True)
            baseline(False,CHECK if split=="check" else FRESH,OUT/split)
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            observe(split,"cpu" if "--cpu" in sys.argv else "cuda")
        elif sys.argv[1] in ("dev","test"):
            observe(sys.argv[1]=="test","cpu" if "--cpu" in sys.argv else "cuda")
        else:
            raise SystemExit("Use baseline, dev, test, check or fresh")
