"""Developer pairs only. CUDA timeline includes idle gaps between submissions."""
from time import perf_counter
import numpy as np
import torch
from .r33_data import read,open_image,lock
from .r33_base import encode,full
from .selective_evidence import forward
from .qwen_chat import QwenChat
from pathlib import Path


def one(m,im,text,short):
    events=[]
    hooks=[]
    def mark(key):
        e=torch.cuda.Event(enable_timing=True)
        e.record()
        events.append((key,e))
    def after(key):
        return lambda *args:mark(key)
    def before(key):
        return lambda *args:mark(key)
    hooks.append(m.model.visual.register_forward_pre_hook(before('pixels')))
    hooks.append(m.lm.layers[0].register_forward_pre_hook(before('prompt')))
    hooks.append(m.lm.layers[3].register_forward_hook(after('early')))
    hooks.append(m.lm.layers[4].register_forward_pre_hook(before('route')))
    hooks.append(m.lm.layers[35].register_forward_hook(after('late')))
    try:
        torch.cuda.synchronize()
        start=perf_counter()
        mark('start')
        vis=encode(m,im)
        mark('vision')
        z=forward(m,vis,text,('selective',))['selective']['z'] if short else full(m,vis,text)
        mark('readout')
        torch.cuda.synchronize()
        ms=1000*(perf_counter()-start)
        parts={n:a.elapsed_time(b) for (_,a),(n,b) in zip(events,events[1:])}
        assert list(parts)==['pixels','vision','prompt','early','route','late','readout']
        return dict(ms=ms,z=z,**parts)
    finally:
        for h in hooks:
            h.remove()


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    m=QwenChat()
    dev=read('dev')
    rows=[]
    for i in range(-2,12):
        r=dev[max(i,0)]
        im=open_image(r['images'][0])
        record={k:one(m,im,r['question'],k=='selective')
                for k in (['full','selective'] if i%2 else ['selective','full'])}
        if i>=0:
            rows.append(record)
    for k in ('full','selective'):
        print(k,{n:round(float(np.median([r[k][n] for r in rows])),3) for n in rows[0][k] if n!='z'})
    lock(Path('examples/latency/profile.json'),rows)


if __name__=='__main__':
    run()
