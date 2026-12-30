"""Fit after the unmodified full-model baseline. Save local weights, publish only hashes."""
from hashlib import sha256
import numpy as np
import torch
from .r31_audit import OUT,records,load,check,fingerprint
from .r31_full import seal
from .balanced_motion import parse,geometry,fit


def digest(params):
    return sha256(b''.join(params[k].tobytes() for k in sorted(params))).hexdigest()


def params():
    with np.load(OUT/'motion.npz',allow_pickle=False) as p:
        data=dict(p)
    check(digest(data)==load(OUT/'training.json')['digest'],'Motion parameters changed')
    return data


def train():
    torch.set_num_threads(2)
    path=OUT/'fit_inputs.json'
    lock=fingerprint(path)
    baseline=fingerprint(OUT/'full_dev.json')
    by=[[],[]]
    for i,(row,z) in enumerate(zip(records()['fit'],load(path)['rows'],strict=True)):
        with np.load(OUT/'cache'/f'{i}.npz',allow_pickle=False) as f:
            check(str(f['lock'])==lock,'Input drift')
            family,order=parse(row['question'],row['options'])
            check(order==row['order'] and row['group']==family,'Target or option map')
            b=np.array([c['boxes'] for c in row['clips']])
            by[family].append((f['v'],f['m'],geometry(f['shape']),(b[...,:2]+b[...,2:])/2,z['labels']))
    models={}
    losses={}
    for k in ('fused','plain','kept'):
        outputs=[fit(*(np.array(a) for a in zip(*rows,strict=True)),k) for rows in by]
        models[k]=np.stack([v for v,l in outputs])
        losses[k]=[l for v,l in outputs]
        print(k,models[k].shape,losses[k],flush=True)
    seal(OUT/'training.json',dict(full=baseline,fit=lock,digest=digest(models),loss=losses,
                                 steps=96,sources=list(map(len,by))))
    np.savez(OUT/'motion.npz',**models)


if __name__=='__main__':
    train()
