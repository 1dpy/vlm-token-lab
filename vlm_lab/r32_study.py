"""One regularization choice on development, then a locked source-level evaluation."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from .r32_data import PUBLIC,PHASES,SIZES,load,lock,dump,key,check,ROOT,OUT,stem_id
from .r32_cache import media,data,stamp,collect,cache_path,extract,ReplayRunner,VideoRunner,fingerprint
from .content_fusion import PARTS,METHODS
from .r29_fit import centered,fit,nll,digest,GRID
from .r29_study import environment

AREA=('attr','rel','obj','global','physics','semantics','abstraction','memory')


def gather(mode,phase):
    arrays=[]
    rows=[]
    tag=stamp()
    for i,r in enumerate(data(mode,phase)):
        with np.load(cache_path(mode,phase,i),allow_pickle=False) as f:
            check(str(f['stamp'])==tag and str(f['source'])==key(str(r)),'Stale result')
            arrays.append({k:f[k] for k in ['base',*PARTS['fusion']]+(['full'] if phase!='fit' else [])})
            item=dict(source=key(r['name']),sha=str(f['sha']),frames=str(f['frames']),items=[])
            for q,idx in zip(r['questions'],f['locations'],strict=True):
                item['items'].append(dict(stem=stem_id(q['question']),group=AREA.index(q['area']),
                                    y=int(q['answer_id']),index=key(str(idx.tolist())),n=len(idx)))
            rows.append(item)
    fields={k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
    return fields,rows,np.array([q['y'] for r in rows for q in r['items']])


def design(a,method,p):
    b=np.sort(a['base'].astype(float),axis=-1)
    factor=1/(1+b[...,-1:]-b[...,-2:-1])
    x=np.concatenate([centered(a[k])/p[k] for k in PARTS[method]],axis=-1)
    return x*factor[...,None]


def scores(a,m,p):
    if m in ('full','drop'):
        return a['full' if m=='full' else 'base']
    return a['base'].astype(float)+design(a,m,p) @ p['w_'+m]


def train(mode):
    a,fit_ids,y=gather(mode,'fit')
    b,dev_ids,t=gather(mode,'dev')
    params={k:float(np.mean(np.sum(centered(a[k])**2,axis=-1))**.5) for k in PARTS['fusion']}
    check(min(params.values())>0,'Degenerate feature')
    report=dict(fit=fit_ids,dev=dev_ids,selection={},grid=list(GRID))
    for m in PARTS:
        x=design(a,m,params)
        u=design(b,m,params)
        w=[fit(x,a['base'],y,r,True) for r in GRID]
        losses=[nll(b['base']+u@v,t) for v in w]
        best=min(range(len(GRID)),key=lambda j:(losses[j],-GRID[j]))
        params['w_'+m]=w[best]
        report['selection'][m]=dict(index=best,loss=losses,dimensions=len(w[best]),
                         fit_hits=int((scores(a,m,params).argmax(1)==y).sum()))
    report.update(digest=digest(params),scores={m:scores(b,m,params).tolist() for m in METHODS})
    print(mode,len(y),len(t),{m:int((np.argmax(z,axis=1)==t).sum()) for m,z in report['scores'].items()},flush=True)
    lock(PUBLIC/(mode+'_training.json'),report)
    np.savez(OUT/mode/'private.npz',**params)


def parameters(mode):
    with np.load(OUT/mode/'private.npz',allow_pickle=False) as z:
        p=dict(z)
    check(digest(p)==load(PUBLIC/(mode+'_training.json'))['digest'],'Parameter drift')
    return p


def plan(mode):
    inputs=load(ROOT/(mode+'.json'))
    for phase in PHASES:
        check(data(mode,phase)==inputs['parts'][phase],'Wrong data')
    rows=inputs['parts']['confirm']
    params=parameters(mode)
    files=['r32_data','r32_study','r32_results','r29_fit','r27_cache','change_frames']
    meta=dict(data=fingerprint(ROOT/(mode+'.json')),screen=inputs['audit'],
              code={n:fingerprint(Path(__file__).with_name(n+'.py')) for n in files},
              protocol=fingerprint(Path('docs/32-protocol.md')),assets=environment(),stamp=stamp(),
              sources=[[key(r['name']),r['sha'],r['frames'],key(str(r))] for r in rows],
              training=fingerprint(PUBLIC/(mode+'_training.json')),digest=digest(params))
    lock(PUBLIC/(mode+'_plan.json'),meta)
    print('Locked',mode,fingerprint(PUBLIC/(mode+'_plan.json')),flush=True)
    return rows,params


def evaluate(engine,mode,params):
    collect(engine,mode,'confirm')
    a,rows,y=gather(mode,'confirm')
    logits={m:scores(a,m,params) for m in METHODS}
    i=0
    for r in rows:
        for q in r['items']:
            q['z']={m:v[i].tolist() for m,v in logits.items()}
            i+=1
    check(i==len(y),'Missing question')
    dest=PUBLIC/(mode+'.jsonl')
    blob=''.join(json.dumps(r,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n' for r in rows)
    if dest.exists():
        check(blob==dest.read_text('utf8'),'Scores changed')
    else:
        dest.write_text(blob,'utf8')


def timing(engine,mode,rows,p):
    from .r27_results import lines
    refs=lines(PUBLIC/(mode+'.jsonl'))
    out=[]
    for i,r in enumerate(rows[:24]):
        ims,t,_,_=media(mode,r)
        q=r['questions'][0]
        ref=refs[i]['items'][0]
        times={m:[] for m in METHODS}
        def one(m):
            v=engine.encode(ims)[0]
            a,idx=extract(engine,v,t,q['question'],q['options'],m)
            return (a['base'] if m=='full' else scores(a,m,p)),idx
        for m in METHODS:
            one(m)
        for j in range(3):
            off=(i+2*j)%len(METHODS)
            for m in METHODS[off:]+METHODS[:off]:
                torch.cuda.synchronize()
                start=perf_counter()
                z,idx=one(m)
                torch.cuda.synchronize()
                times[m].append((perf_counter()-start)*1000)
                check(idx is None or key(str(idx))==ref['index'],'Location mismatch')
                check(np.allclose(z,ref['z'][m],rtol=0,atol=1e-6),'Score mismatch')
        out.append(dict(source=key(r['name']),times=times))
        if (i+1)%6==0:
            print(mode,'timed',i+1,flush=True)
    lock(PUBLIC/(mode+'_times.json'),out)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=SIZES)
    parser.add_argument('stage',choices=['fit','plan','confirm','time'])
    args=parser.parse_args()
    torch.set_num_threads(1)
    mode=args.mode
    if args.stage=='fit':
        return train(mode)
    rows,p=plan(mode)
    if args.stage=='plan':
        return
    torch.set_num_threads(3)
    with torch.inference_mode():
        engine=ReplayRunner(VideoRunner())
        try:
            if args.stage=='confirm':
                evaluate(engine,mode,p)
            if not (PUBLIC/(mode+'_times.json')).exists():
                timing(engine,mode,rows,p)
        finally:
            engine.close()


if __name__=='__main__':
    main()
