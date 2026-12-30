"""Use every archived R27 question, never optimize specifically on the 27 failures."""
from hashlib import sha256
import numpy as np
import torch
from .r27_results import check, load, lines, PUBLIC as OLD
from .r27_data import ROOT as HIST, dump
from .r27_study import media, short_scores
from .r27_cache import prompt
from .r28_data import OUT
from .media import VideoRunner
from .replay_runner import ReplayRunner
from .local_probe import choose
from .retention import probe, resume, motion, positions, UNIFORM, CANDIDATES


def digest(kept):
    return sha256(np.asarray(kept,dtype="<i4").tobytes()).hexdigest()


def validate(engine,ids,v,x,cols,letters,sel,scores,ref):
    full=resume(engine,x,cols,None,letters,eager=True)
    check(np.allclose(full,ref,rtol=0,atol=1e-5),"Full path parity")
    direct=resume(engine,x,cols,sel,letters,eager=True)
    check(np.allclose(direct,scores,rtol=0,atol=1e-5),"Suffix replay parity")


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    rows=load(HIST/"questions.json")
    records=lines(OLD/"videos.jsonl")
    engine=ReplayRunner(VideoRunner())
    try:
        for i,(row,record) in enumerate(zip(rows,records,strict=True)):
            dest=OUT/"dev"/f"{i}.json"
            if dest.exists():
                continue
            frames,t,h,signature=media(row)
            check(record["sha"]==h and record["frames"]==signature,"Development input mismatch")
            v=engine.encode(frames)[0]
            delta=motion(v)
            answers=[]
            for j,(q,a) in enumerate(zip(row["questions"],record["answers"],strict=True)):
                check(q["id"]==a["qid"] and q["answer_id"]==a["label"],"Development alignment")
                stem=q["question"]
                text,letters=prompt(stem,q["options"])
                ids,span=engine.prompt(text,t)
                x,cols,att,score=probe(engine,ids,span,v,stem)
                old=choose(v,att).kept
                check(digest(old)==a["sets"]["176"],"Old selection changed")
                sels={k:positions(score,k,delta) for k in CANDIDATES}
                methods=dict(reuse=old,compact=old,uniform=UNIFORM,**sels)
                scores={k:resume(engine,x,cols,s,letters,compact=k=="compact") for k,s in methods.items()}
                for k,s in sels.items():
                    scores[k+"_early"]=short_scores(engine,ids,v[s],s,letters)
                if i%32==0 and j==0:
                    validate(engine,ids,v,x,cols,letters,sels["region"],scores["region"],a["scores"]["full"])
                answers.append(dict(qid=a["qid"],scores=scores,overlap={k:len(set(old)&set(s))
                    for k,s in sels.items()},tiles=int(len(set((n//64,(n%64)//16,(n%8)//2) for n in old)))))
            dump(dest,dict(sha=h,answers=answers))
            if i%8==7 or not i:
                print(i+1,"/ 128",flush=True)
    finally:
        engine.close()


if __name__=="__main__":
    main()
