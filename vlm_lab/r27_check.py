"""Development diagnostics only. Audit the selected gate against its zero-parameter start."""
import numpy as np
import torch
from .media import VideoRunner
from .r27_data import OUT,old,dump
from .r27_fit import prepare,batch,BATCH
from .r27_study import policy
from .adaptive_merge import gate


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    coef,fit=policy()
    engine=VideoRunner()
    head=engine.net.lm_head.weight[[engine.tok.encode(" "+c,add_special_tokens=False)[0] for c in "ABCD"]]
    cache=[prepare(engine,j,m) for j,m in enumerate(old())]
    if [x[-1] for x in cache]!=fit["history"]:
        raise ValueError("Historical features changed")
    out={}
    for phase in ("fit","dev"):
        subset=[p for p in cache if p[-1]["phase"]==phase]
        group={}
        for name,c in [("constant",torch.zeros_like(coef)),("learned",coef)]:
            runs=[batch(engine,head,subset[j:j+BATCH],c) for j in range(0,len(subset),BATCH)]
            loss,hit=(torch.cat(v) for v in zip(*runs))
            if phase=="dev":
                ref=fit["curve"][0 if name=="constant" else fit["chosen"]]
                if int(hit.sum())!=ref["correct"] or abs(float(loss.mean())-ref["development_loss"])>1.e-5:
                    raise ValueError("Checkpoint mismatch")
            group[name]=dict(correct=int(hit.sum()),loss=round(float(loss.mean()),7))
        g=torch.cat([gate(m.features,coef)[m.support] for _,_,m,*_ in subset]).cpu().numpy()
        out[phase]=dict(n=len(subset),results=group,quartiles=np.percentile(g,[25,50,75]).tolist())
        print(phase,out[phase],flush=True)
    dump(OUT/"diagnostic.json",out)


if __name__=="__main__":
    main()
