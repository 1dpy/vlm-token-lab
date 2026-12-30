"""Cache each source once. Only training/development before the model lock."""
from hashlib import sha256
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
import torch
from .content_fusion import extract,PARTS
from .r32_data import key,check,load,ROOT,OUT,SIZES,PHASES,stem_id
from .change_frames import read
from .media import VideoRunner
from .replay_runner import ReplayRunner
from .temporal_data import fingerprint


def data(mode,phase):
    if mode=='video' and phase!='confirm':
        p=ROOT.parent/'r29'/(phase+'.json')
    else:
        p=ROOT/(mode+'_'+phase+'.json')
    rows=load(p)
    check(len(rows)==SIZES[mode][PHASES.index(phase)],'Sample size')
    return rows


def media(mode,r):
    if mode=='image':
        p=ROOT/mode/(r['name']+'.jpg')
        h=sha256(p.read_bytes()).hexdigest()
        with Image.open(p) as im:
            ims=[im.convert('RGB')]
        t=[0]
        s=h
    else:
        f=ROOT if 'sha' in r else ROOT.parent/'r29'
        p=f/mode/(r['name']+'.npz')
        ims,t,h,s=read(p)
        check(sha256(p.with_suffix('.mp4').read_bytes()).hexdigest()==h,'Wrong video')
    if 'sha' in r:
        check(h==r['sha'] and s==r['frames'],'Changed source')
    return ims,t,h,s


def stamp():
    return key(''.join(fingerprint(Path(__file__).with_name(n+'.py')) for n in
                       ['content_fusion','r32_cache','correctness','media','retention','replay_runner','replay_kernels']))


def cache_path(mode,phase,i):
    return OUT/mode/phase/(str(i)+'.npz')


@torch.inference_mode()
def collect(engine,mode,phase):
    rows=data(mode,phase)
    tag=stamp()
    cache_path(mode,phase,0).parent.mkdir(exist_ok=True,parents=True)
    for i,r in enumerate(rows):
        dest=cache_path(mode,phase,i)
        if dest.exists():
            with np.load(dest,allow_pickle=False) as f:
                check(str(f['stamp'])==tag and str(f['source'])==key(str(r)),'Cache mismatch')
            continue
        images,t,h,s=media(mode,r)
        v=engine.encode(images)[0]
        features=[]
        for j,q in enumerate(r['questions']):
            args=engine,v,t,q['question'],q['options']
            part,idx=extract(*args)
            if phase!='fit':
                part['full']=extract(*args,mode='full')[0]['base']
            if not i and not j and mode=='video':
                from .correctness import extract as reference
                fields,meta=reference(*args,controls=False)
                check(meta[-1]==idx and all(np.array_equal(fields[k],part[k]) for k in fields),'R29 parity')
            check(len(set(idx))*64==len(v)*22,'Budget')
            part['locations']=np.asarray(idx)
            features.append(part)
        tmp=dest.with_suffix('.tmp.npz')
        np.savez(tmp,stamp=tag,source=key(str(r)),sha=h,frames=s,
                 **{k:np.stack([a[k] for a in features]) for k in features[0]})
        tmp.replace(dest)
        if not i or (i+1)%32==0:
            print(mode,phase,i+1,len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=SIZES)
    p.add_argument('phase',choices=PHASES[:2]+('both',))
    a=p.parse_args()
    torch.set_num_threads(3)
    engine=ReplayRunner(VideoRunner())
    try:
        for phase in PHASES[:2] if a.phase=='both' else [a.phase]:
            collect(engine,a.mode,phase)
    finally:
        engine.close()
