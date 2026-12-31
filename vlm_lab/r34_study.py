"""One model, four independent predictions; no decoding or logging inside timers."""
from pathlib import Path
import torch
from . import r33_data as original
from .r33_base import encode,full,check,load,lock
from .r33_results import get
from .r34_data import OUT,PUBLIC,read,image
from .r34_dev import timed
from .r34_results import METHODS,order,seal
from .selective_evidence import forward
from .qwen_chat import QwenChat
from .qwen_replay import QwenReplay
from .temporal_data import fingerprint


def eager(m,frame,q,short):
    v=encode(m,frame)
    if short:
        return forward(m,v,q,('selective',))['selective']
    return dict(z=full(m,v,q))


@torch.inference_mode()
def study():
    from .get_qwen import MODEL,SPEC
    from .download import checksum
    from importlib.metadata import version
    check(all(checksum(MODEL/Path(f).name)==h for f,h in SPEC['files'].items()),'Qwen files changed')
    torch.set_num_threads(3)
    plan=seal()
    plan.update(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                transformers=version('transformers'),bnb=version('bitsandbytes'))
    lock(PUBLIC/'plan.json',plan)
    tag=fingerprint(PUBLIC/'plan.json')
    print('Frozen',tag,flush=True)
    m=QwenChat()
    fast=QwenReplay(m)
    def run(k,frame,q):
        if k.startswith('fast'):
            return fast.run(frame,q,k=='fast_short')
        return eager(m,frame,q,k=='short')
    first=original.read('dev')[0]
    frame=original.open_image(first['images'][0])
    for _ in range(2):
        for k in METHODS:
            run(k,frame,first['question'])
    print('Built',fast.build_ms,flush=True)
    def cohort(name,rows,decode,methods):
        records=[]
        for i,r in enumerate(rows):
            path=OUT/name/f'{i}.json'
            if not path.exists():
                items=[]
                for j,im in enumerate(r['images']):
                    frame=decode(im)
                    q=r['question']
                    before=fast.fallbacks
                    res={k:run(k,frame,q) for k in methods}
                    items.append(dict(sha=im['sha'],results=res,fallbacks=fast.fallbacks-before))
                lock(path,dict(tag=tag,items=items))
            rec=load(path)
            check(rec['tag']==tag,'Cache drift')
            records.append(rec)
            if (i+1)%8==0:
                print(name,i+1,'/',len(rows),flush=True)
        lock(PUBLIC/(name+'.json'),records)
        return records
    fresh=read()
    test=cohort('confirm',fresh,image,METHODS)
    cohort('regression',original.read('confirm'),original.open_image,METHODS[2:])
    timings=[]
    for i,r in enumerate(fresh[:24]):
        for j,im in enumerate(r['images']):
            ix=2*i+j
            path=OUT/'times'/f'{ix}.json'
            if not path.exists():
                frame=image(im)
                sample={k:[] for k in METHODS}
                for t in range(3):
                    for k in order(ix,t):
                        value,elapsed=timed(run,k,frame,r['question'])
                        check(value==test[i]['items'][j]['results'][k],'Timing output mismatch')
                        sample[k].append(elapsed)
                lock(path,dict(sha=im['sha'],tag=tag,ms=sample))
            rec=load(path)
            check(rec['tag']==tag,'Timing drift')
            timings.append(rec)
        print('Timing',i+1,24,flush=True)
    lock(PUBLIC/'times.json',timings)
    path=PUBLIC/'resources.json'
    if not path.exists():
        lock(path,dict(build=fast.build_ms,peak=torch.cuda.max_memory_allocated(),
                       reserved=torch.cuda.max_memory_reserved(),tag=tag))
    print('Peak bytes',torch.cuda.max_memory_allocated(),flush=True)


if __name__=='__main__':
    study()
