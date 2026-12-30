"""Precommitted development gate, single confirmation, independent path timing."""
import argparse
from time import perf_counter
from pathlib import Path
import numpy as np
import torch
from PIL import Image

from .r30_study import (ReplayRunner,VideoRunner,CLOCK,as_images,versions,environment,weights,
                        score,extract,single,choose,short_scores,digest,fingerprint)
from .r31_audit import records,read,load,dump,OUT,LOCK,check
from .r31_full import seal
from .r31_cache import endpoint
from .r31_fit import params
from .r31_stats import gate,timed_ids,TIMED
from .balanced_motion import classify,parse
from .flow import tracks
from .r27_cache import prompt


def scripts():
    files=('r31_data','r31_audit','r31_full','r31_cache','balanced_motion','r31_fit','r31_study','r31_stats','flow')
    return versions()|{k:fingerprint(Path(__file__).with_name(k+'.py')) for k in files}|{
        'policy31':fingerprint(Path('docs/31-protocol.md'))}


def path(phase,i):
    return OUT/(phase+'_scores')/f'{i}.json'


def decision():
    inputs=load(OUT/'dev_inputs.json')['rows']
    trial=[load(path('dev',i)) for i in range(len(inputs))]
    return gate(inputs,trial)


def frozen(phase):
    p=OUT/(phase+'_inputs.json')
    meta=dict(code=scripts(),lock=LOCK,env=environment(),training=fingerprint(OUT/'training.json'),
              data=fingerprint(p),initial=fingerprint(OUT/'full_dev.json'))
    check(load(OUT/'first.json')['env']==meta['env'],'Environment')
    if phase=='confirm':
        prev=load(OUT/'dev_plan.json')
        check(all(meta[k]==v for k,v in prev.items() if k!='data'),'Change after development')
        d=decision()
        check(d==load(OUT/'decision.json') and d['advance'],'Stopped at development')
        meta['decision']=fingerprint(OUT/'decision.json')
    lock=seal(OUT/(phase+'_plan.json'),meta)
    print('Locked',phase,lock,flush=True)
    return load(p)['rows'],lock


def optical(images):
    # Generic moving-corner baseline. Same screen basis, no target annotations.
    events=tracks(images)
    w,h=images[0].size
    return float(events[:,2].sum()/(320*w/max(w,h))) if len(events) else 0.


def run_view(engine,images,stem,opts,params29,model,turns,prior=None):
    v=engine.encode(images)[0]
    movement=optical(images)
    flow=[-movement-.09,movement-.09,0.]
    out=[]
    shape=images[0].size[::-1]
    for t in range(turns):
        menu=opts[t:]+opts[:t]
        _,order=parse(stem,menu)
        f,meta=extract(engine,v,CLOCK,stem,menu,False)
        ids,_,letters,_,_,att,kept=meta
        old=choose(v,att.cpu().numpy()).kept
        full=prior if prior is not None and t==0 else engine.predict(engine.inputs(ids,v,list(range(512))),letters)[1]
        z=dict(full=full,drop=short_scores(engine,ids,v[old],old,letters),
               retain=f['base'].tolist(),correct=score(f,'correct',params29).tolist(),
               flow=[flow[j] for j in order])
        a,m=endpoint(v,kept)
        for k in ('dense','plain','kept','fused'):
            s,centers,_=classify(a,m,shape,stem,menu,z['full' if k=='dense' else 'retain'],model,k)
            z[k]=s.tolist()
        out.append(dict(scores=z,grid=digest(kept),center=centers[:,0].tolist()))
    return out


def solo(engine,images,stem,opts,p29,net,k):
    if k in ('full','retain','drop'):
        return single(engine,images,CLOCK,stem,opts,k,'region')
    v=engine.encode(images)[0]
    if k=='dense':
        ids,_=engine.prompt(prompt(stem,opts)[0],CLOCK)
        z=engine.predict(engine.inputs(ids,v,list(range(512))),'ABC')[1]
        a=v.reshape(8,64,-1)[[0,7]].cpu().numpy()
        m=np.ones((2,64),bool)
    else:
        f,meta=extract(engine,v,CLOCK,stem,opts,False)
        if k=='correct':
            return score(f,'correct',p29)
        z=f['base']
        a,m=endpoint(v,meta[-1])
    return classify(a,m,images[0].size[::-1],stem,opts,z,net,k)[0]


def timing(engine,rows,inputs,lock,p29,net):
    for i in timed_ids(inputs):
        target=OUT/'times'/f'{i}.json'
        if target.exists():
            check(load(target)['plan']==lock,'Stale time')
            continue
        row=rows[i]
        views=read('confirm',i,row,inputs[i])
        ref=load(path('confirm',i))['clips']
        costs=[]
        for j,x in enumerate(views):
            images=as_images(x)
            rounds=[]
            for t in range(-1,3):
                first=(i+j+t)%len(TIMED)
                times={}
                for k in TIMED[first:]+TIMED[:first]:
                    torch.cuda.synchronize()
                    start=perf_counter()
                    z=solo(engine,images,row['question'],row['options'],p29,net,k)
                    torch.cuda.synchronize()
                    times[k]=round(1000*(perf_counter()-start),4)
                    check(np.allclose(z,ref[j][0]['scores'][k],rtol=0,atol=1e-5),'Timed path mismatch '+k)
                if t>=0:
                    rounds.append(times)
            costs.append(rounds)
        dump(target,dict(plan=lock,index=i,ms=costs))
        print('timed',i,flush=True)


@torch.inference_mode()
def run(phase):
    torch.set_num_threads(3)
    model=params()
    p29=weights()
    entries,lock=frozen(phase)
    rows=records()[phase]
    stage=phase=='dev'
    baseline=load(OUT/'full_dev.json')['scores'] if stage else None
    engine=ReplayRunner(VideoRunner())
    grey={}
    try:
        for i,(row,d) in enumerate(zip(rows,entries,strict=True)):
            dest=path(phase,i)
            if dest.exists():
                check(load(dest)['plan']==lock,'Stale trial')
                continue
            x=read(phase,i,row,d)
            q,opts=row['question'],row['options']
            args=(q,opts,p29,model)
            clips=[run_view(engine,as_images(a),*args,1 if stage else 3,
                            baseline[i][j] if stage else None) for j,a in enumerate(x)]
            g=(q,tuple(opts),tuple(x.shape[2:4]))
            if g not in grey:
                neutral=[Image.new('RGB',x.shape[2:4][::-1],(128,128,128)) for _ in range(8)]
                grey[g]=run_view(engine,neutral,*args,1)[0]['scores']
            dump(dest,dict(plan=lock,index=i,source=d['source'],clips=clips,gray=grey[g]))
            if (i+1)%6==0:
                print(phase,i+1,'/',len(rows),flush=True)
        if stage:
            result=decision()
            seal(OUT/'decision.json',result)
            print(result,flush=True)
        else:
            timing(engine,rows,entries,lock,p29,model)
    finally:
        engine.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('dev','confirm'))
    run(p.parse_args().phase)
