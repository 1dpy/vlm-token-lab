"""Audit physical inputs before a model is run. Each source contributes one triple."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import numpy as np
from PIL import Image
from .r31_data import ROOT,OUT,load,dump,key,check,stem_id,PHASES
from .r30_data import history
from .temporal_data import fingerprint
from .r30_audit import OUT as PREVIOUS

LOCK='2a4d350cc2534965eb2d455042851c5fa2c60bec93c35f9a9410258912791429'


def records():
    p=ROOT/'triples.json'
    check(fingerprint(p)==LOCK,'Changed sources')
    return load(p)


def target(clip):
    a,b=clip['boxes']
    dx=(b[0]+b[2]-a[0]-a[2])/2
    check(abs(dx)>=.20-1e-9 or abs(dx)<=.025+1e-9,'Ambiguous movement')
    return 2 if abs(dx)<.1 else int(dx>0)


def signature(frames):
    v=np.stack([np.asarray(Image.fromarray(a).convert('L').resize((9,8),Image.Resampling.LANCZOS)) for a in frames])
    return int.from_bytes(np.packbits(v[:,:,1:]>v[:,:,:-1]).tobytes(),'big')


def video(row):
    import av
    from io import BytesIO
    p=ROOT/'video'/(row['name']+'.mp4')
    data=p.read_bytes()
    sha=sha256(data).hexdigest()
    spans=[v['span'] for v in row['clips']]
    ids=[np.linspace(*s,8).round().astype(int).tolist() for s in spans]
    needed={t for v in ids for t in v}
    frames={}
    with av.open(BytesIO(data)) as container:
        stream=container.streams.video[0]
        stream.thread_count=2
        scale=min(1.,448/max(stream.width,stream.height))
        w,h=[max(2,round(t*scale/2)*2) for t in (stream.width,stream.height)]
        for i,f in enumerate(container.decode(stream)):
            if i in needed:
                frames[i]=f.reformat(width=w,height=h,format='rgb24',interpolation='AREA').to_ndarray()
            if i==max(needed):
                break
    check(frames.keys()==needed,'Frame bounds')
    x=np.array([[frames[i] for i in seq] for seq in ids])
    return sha,x


def describe(row,h,x):
    labels=[target(c) for c in row['clips']]
    check(sorted(labels)==[0,1,2] and sorted(row['order'])==[0,1,2],'Unbalanced source')
    dx=[round((b[0]+b[2]-a[0]-a[2])/2,7) for a,b in (c['boxes'] for c in row['clips'])]
    return dict(source=key(row['name']),video=h,frames=[sha256(f.tobytes()).hexdigest() for f in x],
                target=key(row['noun']),stem=stem_id(row['question']),group=row['group'],delta=dx,
                labels=labels,order=row['order'])


def read(phase,i,r,entry):
    with np.load(OUT/phase/(str(i)+'.npz'),allow_pickle=False) as a:
        x=a['frames']
        check(describe(r,str(a['sha']),x)==entry,'Stale frames')
        return x


def audit(phase):
    rows=records()[phase]
    folder=OUT/phase
    folder.mkdir(exist_ok=True,parents=True)
    files,frames=history()
    earlier=[int(v,16) for v in load(PREVIOUS/'historical.json')]
    for prev in ('dev','confirm'):
        earlier.extend(int(h,16) for h in load(PREVIOUS/(prev+'_local.json')))
        for t in load(PREVIOUS/(prev+'_inputs.json'))['rows']:
            files.update(z[1] for z in t['sources'])
            frames.update(z[2] for z in t['sources'])
            frames.add(t['second'])
    check(len(files)==4034 and len(earlier)==1632,'History missing')
    other=[]
    for prev in ('dev','fit','confirm'):
        if prev==phase:
            break
        other.extend(int(h,16) for h in load(OUT/(prev+'_local.json')))
        for z in load(OUT/(prev+'_inputs.json'))['rows']:
            files.add(z['video'])
            frames.update(z['frames'])
    def one(ir):
        i,r=ir
        path=folder/(str(i)+'.npz')
        if not path.exists():
            h,x=video(r)
            tmp=folder/(str(i)+'.tmp.npz')
            np.savez(tmp,sha=h,frames=x,lock=LOCK)
            tmp.replace(path)
        else:
            with np.load(path,allow_pickle=False) as a:
                h,x=str(a['sha']),a['frames']
                check(str(a['lock'])==LOCK and sha256((ROOT/'video'/(r['name']+'.mp4')).read_bytes()).hexdigest()==h,'Stale cache')
        return describe(r,h,x),[signature(v) for v in x]
    sig=[]
    entries=[]
    screen=dict(historical=512,previous=512,within=512)
    with ThreadPoolExecutor(4) as workers:
        for t,values in workers.map(one,enumerate(rows)):
            check(t['video'] not in files and len(set(t['frames'])-frames)==3,'Repeated source')
            files.add(t['video'])
            frames.update(t['frames'])
            for name,past in [('historical',earlier),('previous',other),('within',sig)]:
                if past:
                    screen[name]=min(screen[name],min((v^u).bit_count() for v in values for u in past))
            sig.extend(values)
            entries.append(t)
            if len(entries)%6==0:
                print(phase,len(entries),screen,flush=True)
    check(min(screen.values())>25,'Investigate similar sources')
    dump(OUT/(phase+'_local.json'),[format(v,'0128x') for v in sig])
    dump(OUT/(phase+'_inputs.json'),dict(screen=screen,rows=entries))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=PHASES)
    audit(p.parse_args().phase)
