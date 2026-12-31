"""Validate replay on the sealed R33 developer pairs only."""
from time import perf_counter
import numpy as np
import torch
from .r33_base import read,open_image,encode,check,load,lock
from .r33_results import get
from .qwen_chat import QwenChat
from .qwen_replay import QwenReplay
from .r34_data import PUBLIC


def compare(a,b):
    def label(x):
        return x[1]>x[0]
    return (label(a['z'])==label(b['z']) and all(a.get(k)==b.get(k) for k in ['idx','counts']))


def timed(fn,*args):
    torch.cuda.synchronize()
    t=perf_counter()
    result=fn(*args)
    torch.cuda.synchronize()
    return result,1000*(perf_counter()-t)


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    m=QwenChat()
    fast=QwenReplay(m)
    base=get('dev','qwen')
    co=get('dev','compressed')
    data=read('dev')
    im=open_image(data[0]['images'][0])
    vis=encode(m,im)[0]
    v=fast.encode(im)[0]
    print('Visual parity',torch.equal(vis,v),(vis-v).abs().max().item())
    check(torch.equal(vis,v),'Encoder mismatch')
    for short in [False,True]:
        output=fast.run(im,data[0]['question'],short)
        print('Warm',short,output['z'],fast.build_ms,'peak',torch.cuda.max_memory_allocated())
    rows=[]
    for i,r in enumerate(data):
        for j,im in enumerate(r['images']):
            item={}
            frame=open_image(im)
            for short in ([False,True] if j==0 else [True,False]):
                ref=co[i]['items'][j]['selective'] if short else dict(z=base[i]['full'][j])
                a,t=timed(fast.run,frame,r['question'],short)
                item['short' if short else 'full']=dict(ms=t,match=compare(a,ref),exact=a==ref,z=a['z'])
                if not compare(a,ref):
                    print('Drift',i,j,short,a,ref)
            rows.append(item)
        if i in [0,3,11,31]:
            times=np.array([[a[k]['ms'] for k in ('full','short')] for a in rows])
            print('Pairs',i+1,'ms',np.median(times,axis=0),'saved',np.median(1-times[:,1]/times[:,0]))
    ok=all(x['match'] for row in rows for x in row.values())
    exact=sum(x['exact'] for row in rows for x in row.values())
    result=dict(rows=rows,build=fast.build_ms,peak=torch.cuda.max_memory_allocated(),fallbacks=fast.fallbacks,
                exact=exact,advance=bool(ok and np.median(1-times[:,1]/times[:,0])>=.05))
    print('Go',result['advance'],'exact',exact,'fallbacks',fast.fallbacks)
    lock(PUBLIC/'dev.json',result)


if __name__=='__main__':
    run()
