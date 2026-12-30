"""Frozen compression pass, with cached predictions separate from standalone timing."""
import argparse
from pathlib import Path
from time import perf_counter
import torch

from .r33_base import encode,full,gate,read,open_image,check,load,lock,PUBLIC,OUT,fingerprint
from .selective_evidence import forward,ARMS
from .qwen_chat import QwenChat

TIMED=('full',*ARMS)


def freeze(phase):
    dev=read('dev')
    decision=gate(load(PUBLIC/'dev_qwen.json'),dev)
    check(decision==load(PUBLIC/'gate.json') and decision['advance'],'No compression after failed gate')
    meta=dict(gate=fingerprint(PUBLIC/'gate.json'),
              code={name:fingerprint(Path(__file__).with_name(name+'.py')) for name in
                    ('selective_evidence','r33_results','r33_study','llava')})
    if phase=='confirm':
        prior=load(PUBLIC/'dev_plan.json')
        check(all(prior[k]==v for k,v in meta.items()),'Compression method changed')
    meta['base']=fingerprint(PUBLIC/(phase+'_base.json'))
    for k in ('smol','qwen'):
        file=PUBLIC/(phase+'_'+k+'.json')
        check(all(row['tag']==meta['base'] for row in load(file)),'Basis drift')
        meta[k]=fingerprint(file)
    path=PUBLIC/(phase+'_plan.json')
    lock(path,meta)
    return fingerprint(path)


def measure(m,rows,results,tag):
    native=load(PUBLIC/'confirm_qwen.json')
    records=[]
    for i,r in enumerate(rows[:12]):
        for j,im in enumerate(r['images']):
            p=OUT/'times'/f'{i}_{j}.json'
            if p.exists():
                rec=load(p)
                check(rec['tag']==tag,'Timing drift')
            else:
                frame=open_image(im)
                def one(k):
                    vis=encode(m,frame)
                    if k=='full':
                        return full(m,vis,r['question'])
                    return forward(m,vis,r['question'],(k,))[k]
                for k in TIMED:
                    one(k)
                times={k:[] for k in TIMED}
                for t in range(3):
                    offset=(i*2+j+2*t)%len(TIMED)
                    for k in TIMED[offset:]+TIMED[:offset]:
                        torch.cuda.synchronize()
                        start=perf_counter()
                        y=one(k)
                        torch.cuda.synchronize()
                        times[k].append(1000*(perf_counter()-start))
                        ref=native[i]['full'][j] if k=='full' else results[i]['items'][j][k]
                        check(y==ref,'Timing output drift')
                rec=dict(tag=tag,sha=im['sha'],ms=times)
                lock(p,rec)
            records.append(rec)
        print('Timing',i+1,'/12 pairs',flush=True)
    lock(PUBLIC/'times.json',records)


def repair_development_order(model):
    # One-time archive migration, only for the already scored development
    # cohort. Clean independent runs use the normal four-arm path below.
    previous=load(PUBLIC/'order_audit.json')
    tag=freeze('dev')
    current=load(PUBLIC/'dev_plan.json')
    check(all(previous['plan'][k]==v for k,v in current.items() if k!='code'),'Input drift')
    updated=[]
    for i,(row,old) in enumerate(zip(read('dev'),previous['records'],strict=True)):
        p=OUT/'dev'/'compressed'/f'{i}.json'
        if not p.exists():
            items=[]
            for im,item in zip(row['images'],old['items'],strict=True):
                v=encode(model,open_image(im))
                result=forward(model,v,row['question'],('uniform',))
                check(result['uniform']['idx']==sorted(item['uniform']['idx']),'Changed grid')
                items.append(item|result)
            lock(p,dict(tag=tag,items=items))
        rec=load(p)
        check(rec['tag']==tag,'Order audit cache')
        updated.append(rec)
    lock(PUBLIC/'dev_compressed.json',updated)
    print('Checked uniform order on development only',len(updated),flush=True)


@torch.inference_mode()
def run(phase):
    torch.set_num_threads(3)
    rows=read(phase)
    model=None
    if phase=='confirm' and not (PUBLIC/'dev_compressed.json').exists() and (PUBLIC/'order_audit.json').exists():
        model=QwenChat()
        repair_development_order(model)
    tag=freeze(phase)
    print('Locked',phase,tag,flush=True)
    if model is None:
        model=QwenChat()
    results=[]
    for i,r in enumerate(rows):
        p=OUT/phase/'compressed'/f'{i}.json'
        if p.exists():
            rec=load(p)
            check(rec['tag']==tag,'Changed cache')
        else:
            items=[]
            for im in r['images']:
                visual=encode(model,open_image(im))
                items.append(forward(model,visual,r['question'],parity=i==0))
            rec=dict(tag=tag,items=items)
            lock(p,rec)
        results.append(rec)
        if not i or (i+1)%8==0:
            print(phase,'compressed',i+1,'/',len(rows),flush=True)
    lock(PUBLIC/(phase+'_compressed.json'),results)
    if phase=='confirm':
        measure(model,rows,results,tag)
    print('peak allocated bytes',torch.cuda.max_memory_allocated(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['dev','confirm'])
    run(p.parse_args().phase)
