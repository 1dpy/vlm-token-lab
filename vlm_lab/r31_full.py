"""Development baseline, before learning any motion parameters."""
import torch
import numpy as np
from .r31_audit import OUT,LOCK,records,read,load,dump,check
from .r30_study import CLOCK,as_images,ReplayRunner,VideoRunner,environment,fingerprint,single
from pathlib import Path


def seal(p,value):
    if p.exists():
        check(load(p)==value,'Protocol drift: '+p.name)
    else:
        dump(p,value)
    return fingerprint(p)


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    p=OUT/'dev_inputs.json'
    rows=load(p)['rows']
    plan=seal(OUT/'first.json',dict(inputs=fingerprint(p),lock=LOCK,env=environment(),
              protocol=fingerprint(Path('docs/31-protocol.md')),program=fingerprint(Path(__file__))))
    engine=ReplayRunner(VideoRunner())
    scores=[]
    try:
        for i,(r,d) in enumerate(zip(records()['dev'],rows,strict=True)):
            path=OUT/'first'/f'{i}.json'
            if not path.exists():
                group=read('dev',i,r,d)
                z=[single(engine,as_images(x),CLOCK,r['question'],r['options'],'full','region') for x in group]
                dump(path,dict(plan=plan,scores=z))
            v=load(path)
            check(v['plan']==plan,'Stale full result')
            scores.append(v['scores'])
    finally:
        engine.close()
    result=np.take_along_axis(np.array([d['order'] for d in rows]),np.argmax(scores,axis=-1),axis=1)
    y=np.array([d['labels'] for d in rows])
    summary=dict(plan=plan,scores=scores,hits=int((y==result).sum()),triples=int((y==result).all(1).sum()),
                 matrix=np.bincount((3*y+result).flatten(),minlength=9).reshape(3,3).tolist())
    seal(OUT/'full_dev.json',summary)
    print('Development full 54 questions',summary['hits'],'triples',summary['triples'],summary['matrix'])


if __name__=='__main__':
    run()
