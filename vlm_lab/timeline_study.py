"""Same model, same inputs for all time-note conditions, unrestricted first token."""
from pathlib import Path
import json
import numpy as np

from .moment_study import cases, cache, preload, read_window, metrics
from .timeline import timeline, time_note

OUT=Path("runs/timeline")
OLD=Path("examples/moments/frames.jsonl")


def predict(run,visual,times,prompt,hint):
    import torch
    args,_=run.prepare(visual,"video",times,prompt,[],hint)
    seq,embed,pos=args[:3]
    hidden=run.lm(inputs_embeds=embed,position_ids=pos,use_cache=False,
                  attention_mask=torch.ones_like(seq)).last_hidden_state
    logits=run.net.lm_head(hidden[:,-1]).float()
    tok=run.penalty(seq,logits).argmax(-1).item()
    word=run.proc.tokenizer.decode([tok]).strip()
    return word if word in list("ABCD") else None


def study(dev=False):
    import torch
    from .qwen_chat import QwenChat
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/("dev.jsonl" if dev else "answers.jsonl")
    old={r["row"]:r for r in map(json.loads,OLD.read_bytes().splitlines())}
    rows=[r for r in cases() if r["split"]==("dev" if dev else "test")]
    done=[json.loads(x)["row"] for x in path.read_bytes().splitlines()] if path.exists() else []
    assert done==[r["row"] for r in rows[:len(done)]]
    if len(done)==len(rows):
        return
    run=QwenChat()
    with torch.inference_mode(),path.open("a",encoding="utf8") as out:
        for i,(r,(times,images)) in enumerate(preload(rows[len(done):],read_window),len(done)+1):
            prev=old[r["row"]]
            assert all(prev[k]==v for k,v in metrics(r).items())
            assert np.allclose(times,prev["times"],atol=.00001)
            with np.load(cache(r)) as f:
                main=timeline(f["raw"],f["motion"],times)
                wrong=timeline(f["other"],f["motion"],times)
                features={k:f[k].astype(float).tolist() for k in ("raw","motion","other","times")}
            ids=main["picks"]
            visual=run.encode("video",[images[k] for k in ids])
            n=len(visual.values)
            if not dev:
                assert n==prev["tokens"]["uniform"]
            prompt=r["question"]+"".join("\n"+k+". "+v for k,v in zip("ABCD",r["candidates"],strict=True))
            prompt+="\n请根据视频只回答正确选项的英文字母。"
            hints={"coverage":"","time":time_note(main),"wrong_note":time_note(wrong)}
            if dev:
                hints={"coverage":""}
            preds={k:predict(run,visual,[times[j] for j in ids],prompt,h) for k,h in hints.items()}
            mapping=[next(k for k,v in zip("ABCD",r["candidates"]) if s in v.lower())
                     for s in ("beginning","middle","end of","throughout")]
            result=dict(row=r["row"],source=prev["source"],features=features,layout=main,
                        distractor=wrong["peak"],tokens=n,predictions=preds,order=mapping)
            print(json.dumps(result,separators=(",",":")),file=out,flush=True)
            if i%5==0:
                print("timeline",i,len(rows),flush=True)


if __name__=="__main__":
    import sys
    study("--dev" in sys.argv)
