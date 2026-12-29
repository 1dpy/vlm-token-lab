"""Fit only the eight gate coefficients through frozen language layers. No test inputs."""
import json
from hashlib import sha256
import numpy as np
import torch
import torch.nn.functional as F
from .adaptive_merge import FEATURES,describe,gate,select,uncertainty
from .r27_data import OUT,old,dump
from .replay_kernels import language
from .media import VideoRunner
from .temporal_data import fingerprint

SEED=2701
EPOCHS=4
BATCH=4
FIT=OUT/"fit.json"
WEIGHTS=OUT/"gate.npy"


def objective(logits,labels,teacher):
    # Match the full distribution over legal labels as well as the actual answer.
    target=F.one_hot(labels,logits.shape[-1]).float()
    return -((.65*target+.35*teacher.float().softmax(-1))*logits.float().log_softmax(-1)).sum(-1)


def prepare(r,j,meta):
    phase,task,i,src,_,row=meta
    with np.load(OUT/"cache"/f"{j}.npz",allow_pickle=False) as d:
        if (str(d["src"]),int(d["index"]),str(d["phase"]))!=(src,i,phase):
            raise ValueError("Cache/source mismatch")
        v=torch.from_numpy(d["v"]).cuda()
        ids=torch.from_numpy(d["ids"]).cuda()
        att=d["weights"]
        plan=select(v,att,176)
        pack=describe(v,v,plan.kept,att,(8,8,8))
        short=r.inputs(ids,pack.base,plan.kept)["input_ids"][0]
        x=r.net.model.text_model.embed_tokens(short)
        cols=torch.where(short==r.image_id)[0]
        if len(cols)!=176 or len(d["full"])!=4 or len(set(plan.kept))!=176:
            raise ValueError("Incorrect training budget or label count")
        return (x,cols,pack,int(d["label"]),d["full"].tolist(),
                dict(sha=str(d["sha"]),source=src,task=int(d["task"]),phase=phase,
                     entropy=uncertainty(att),n=int(pack.support.sum())))


def batch(r,head,items,coef):
    emb,loc,pack,labels,teacher,meta=zip(*items)
    vals,delta,x,_=(torch.stack(a) for a in zip(*pack))
    u=gate(x,coef)
    merged=(vals.float()+u[...,None]*delta).to(vals.dtype)
    z=torch.nn.utils.rnn.pad_sequence(emb,batch_first=True)
    b=torch.arange(len(items),device=z.device)
    z[b[:,None],torch.stack(loc)]=merged
    h=language(r.net,z,30)
    end=torch.tensor([len(t)-1 for t in emb],device=z.device)
    h=r.net.model.text_model.norm(h[b,end])
    logits=F.linear(h,head).float()
    y=torch.tensor(labels,device=z.device)
    losses=objective(logits,y,torch.tensor(teacher,device=z.device))
    return losses,(logits.argmax(-1)==y).int()


def main():
    from .video_study import verify_assets
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    model=verify_assets()
    r=VideoRunner()
    r.net.requires_grad_(False)
    head=r.net.lm_head.weight[[r.tok.encode(" "+c,add_special_tokens=False)[0] for c in "ABCD"]]
    data=[prepare(r,j,ex) for j,ex in enumerate(old())]
    if any(len({x[5][k] for x in data})!=320 for k in ("source","sha")):
        raise ValueError("Training overlap")
    train=[p for p in data if p[5]["phase"]=="fit"]
    dev=[p for p in data if p[5]["phase"]=="dev"]
    if (len(train),len(dev))!=(256,64):
        raise ValueError("Unexpected split")
    coef=torch.nn.Parameter(torch.zeros(len(FEATURES),device="cuda"))
    opt=torch.optim.Adam([coef],lr=.045)
    results=[]
    best=float("inf")
    threshold=float(np.median([x[5]["entropy"] for x in train]))
    print("Frozen backbone. Trainable parameters:",sum(p.numel() for p in (coef,) if p.requires_grad),flush=True)
    for epoch in range(EPOCHS+1):
        train_loss=[]
        if epoch:
            indexes=rng.permutation(len(train))
            for j in range(0,len(train),BATCH):
                opt.zero_grad(set_to_none=True)
                losses,_=batch(r,head,[train[i] for i in indexes[j:j+BATCH]],coef)
                loss=losses.mean()+.001*coef.square().sum()
                (loss*32).backward()
                coef.grad.div_(32.)
                torch.nn.utils.clip_grad_norm_([coef],1.,error_if_nonfinite=True)
                opt.step()
                train_loss.append(losses.detach())
                if j%64==0:
                    print(epoch,j,"/256",flush=True)
        with torch.no_grad():
            rows=[batch(r,head,dev[j:j+BATCH],coef) for j in range(0,len(dev),BATCH)]
            val,acc=(torch.cat(t) for t in zip(*rows))
            val_loss=float(val.mean())
            stats=dict(epoch=epoch,train_loss=float(torch.cat(train_loss).mean()) if epoch else None,
                       development_loss=val_loss,correct=int(acc.sum()),norm=float(coef.norm()))
            print(stats,flush=True)
            results.append(stats)
            if epoch and val_loss<best:
                best=val_loss
                checkpoint=coef.cpu().numpy().copy()
                step=epoch
    np.save(WEIGHTS,checkpoint,allow_pickle=False)
    info=dict(seed=SEED,batch=BATCH,epochs=EPOCHS,chosen=step,curve=results,threshold=threshold,
              features=FEATURES,digest=sha256(WEIGHTS.read_bytes()).hexdigest(),
              history=[d[5] for d in data],model=model,
              code={k:fingerprint(__file_path(k)) for k in ("r27_fit","r27_cache","adaptive_merge","r27_data")})
    dump(FIT,info)
    print("Chosen epoch",step,"peak MiB",round(torch.cuda.max_memory_allocated()/2**20),flush=True)


def __file_path(name):
    from pathlib import Path
    return Path(__file__).with_name(name+".py")


if __name__=="__main__":
    main()
