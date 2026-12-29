"""Paired local verification on the two leading person hypotheses."""
import json

from .action_data import DEST,CHECK,FRESH
from .attribute_data import DEST as OLD,EXTRA
from .attribute_study import image,previous
from .person_results import PUBLIC,OUT,collect,encode,order
from .attributes import description
from .person import weights
from .verify_crop import compare_pair


def earlier():
    return [r for stem in ("dev","test","check") for r in previous(PUBLIC/(stem+".jsonl"))]


def candidates(rows):
    for r in encode(rows):
        ids=order(r,weights())
        if len(ids)>=2:
            yield r,ids[:2]


def study():
    import torch
    from .qwen_chat import QwenChat
    torch.set_num_threads(4)
    run=None
    for fresh in (False,True):
        rows=collect("fresh") if fresh else earlier()
        path=OUT/("compare-new.jsonl" if fresh else "compare-old.jsonl")
        jobs=list(candidates(rows))
        done=previous(path)
        assert [(v["image"],v["index"],v["ids"]) for v in done]==[
            (r["image"],r["index"],ids) for r,ids in jobs[:len(done)]]
        if len(done)==len(jobs):
            continue
        if run is None:
            run=QwenChat()
        with torch.inference_mode(),path.open("a",encoding="utf8") as f:
            for n,(r,ids) in enumerate(jobs[len(done):],len(done)+1):
                dest={"confirm":EXTRA,"new":DEST,"check":CHECK,"fresh":FRESH}.get(r["split"],OLD)
                frame=image(r["image"],dest)
                boxes=[r["boxes"][j] for j in ids]
                vals=compare_pair(run,frame,description(r["query"]),boxes)
                print(json.dumps(dict(image=r["image"],index=r["index"],ids=ids,scores=vals)),file=f,flush=True)
                if n%8==0 or n==len(jobs):
                    print(path.stem,n,len(jobs),flush=True)


if __name__=="__main__":
    study()
