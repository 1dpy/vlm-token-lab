"""Training features. No code path here reads validation frames or validation answers."""
from pathlib import Path
import torch
import numpy as np
from .r31_audit import read,records,OUT,load,check
from .r30_study import CLOCK,as_images,ReplayRunner,VideoRunner,fingerprint
from .retention import probe,positions
from .r27_cache import prompt


def endpoint(v,kept):
    pos=np.asarray(kept)
    mask=np.zeros(512,bool)
    mask[pos]=True
    check(len(pos)==mask.sum()==176,'Expected 176 unique positions')
    ids=[0,7]
    a=v.detach().reshape(8,64,-1)[ids].cpu().numpy().copy()
    return a,mask.reshape(8,64)[ids]


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    check((OUT/'full_dev.json').exists(),'Evaluate the full model first')
    p=OUT/'fit_inputs.json'
    inputs=load(p)['rows']
    lock=fingerprint(p)
    engine=ReplayRunner(VideoRunner())
    folder=OUT/'cache'
    folder.mkdir(exist_ok=True)
    try:
        for i,(r,d) in enumerate(zip(records()['fit'],inputs,strict=True)):
            dest=folder/f'{i}.npz'
            if dest.exists():
                with np.load(dest,allow_pickle=False) as f:
                    check(str(f['lock'])==lock,'Stale features')
                continue
            frames=read('fit',i,r,d)
            ids,span=engine.prompt(prompt(r['question'],r['options'])[0],CLOCK)
            data=[]
            for x in frames:
                v=engine.encode(as_images(x))[0]
                *_,rel=probe(engine,ids,span,v,r['question'])
                data.append(endpoint(v,positions(rel,'region')))
            a,m=zip(*data)
            tmp=folder/f'{i}.temp.npz'
            np.savez(tmp,lock=lock,v=np.array(a),m=np.array(m),shape=frames.shape[2:4])
            tmp.replace(dest)
            if i%12==11:
                print('fit features',i+1,flush=True)
    finally:
        engine.close()


if __name__=='__main__':
    run()
