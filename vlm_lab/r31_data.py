"""Natural three-way contrasts, generated solely from Perception Test tracks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
import re
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile,crc32

from .r30_data import annotations,load,dump,check,Videos,member,stem_id,key as oldid
from .r29_data import TrainingArchive,TRAIN,BASE,ROOT as R29,key as id29
from .get_video import get

ROOT=Path('data/r31')
OUT=Path('runs/r31')
PUBLIC=Path('examples/balance')
PHASES=('fit','dev','confirm')
N={'fit':(48,24,0),'dev':(12,6,0),'confirm':(48,12,12)}
FAMILIES=(('person',),('bottle','book'),('ball','cup','box'))
QUESTIONS=(
 'What is the overall horizontal displacement of the {}?',
 'Which way has the {} shifted from the first frame to the last?',
 'Comparing the two ends of the clip, how has the {} shifted on the horizontal axis?',
 'Relative to the start, what is the final horizontal displacement of the {}?',
 'How does the horizontal position of the {} at the end compare with its initial position?')
MENUS=(('Toward the left','Toward the right','Almost unchanged'),
       ('Further left','Further right','About the same horizontal position'),
       ('To the left','To the right','No appreciable horizontal change'),
       ('Leftward','Rightward','Little or no net horizontal shift'))

def key(s):
    return sha256(('r31-contrast/'+s).encode()).hexdigest()


def pools():
    seen={v[0] for r in load(Path('examples/correctness/plan.json'))['inputs'].values() for v in r}
    past={v[0] for k in ('dev','confirm') for r in load(Path('examples/counterfactual')/(k+'_inputs.json'))['rows'] for v in r['sources']}
    valid={n:d for n,d in annotations().items() if oldid(n) not in past}
    for path,h in TRAIN.items():
        get((BASE+path,R29/Path(path).name,h))
    cut=load(R29/'cut_frame_mapping_train.json')
    with ZipFile(R29/'train_annotations.zip') as z:
        parts=re.split(rb'"(video_\d+)": \{"metadata": ',z.read('all_train.json'))
    train={}
    for n,p in zip(parts[1::2],parts[2::2]):
        n=n.decode()
        if cut.get(n)!=-1 or id29(n) in seen:
            continue
        d=json.JSONDecoder().raw_decode('{"metadata": '+p.decode())[0]
        train[n]={k:d.get(k,[]) for k in ('metadata','object_tracking')}
    check(len(train)==1729 and len(valid)==4202 and not train.keys()&valid.keys(),'Source split changed')
    return train,valid


def triplet(obj,count):
    # x is the center of the annotated visible bounding box, in screen coordinates.
    pts=[]
    for t,b,masked in zip(obj['frame_ids'],obj['bounding_boxes'],obj['is_masked'],strict=True):
        if masked or len(b)!=4 or not 0<=min(b)<=max(b)<=1 or t>=count-1:
            continue
        w,h=b[2]-b[0],b[3]-b[1]
        if min(w,h)>=.055 and w*h>=.012 and w<=.87:
            pts.append((t,(b[0]+b[2])/2,b))
    chosen=[None]*3
    for i,(t,x,b) in enumerate(pts):
        for j in range(i+1,len(pts)):
            u,y,c=pts[j]
            if u-t>135:
                break
            if u-t<21:
                continue
            dx=y-x
            if abs(dx)>=.20:
                k=int(dx>0)
            elif abs(dx)<=.025 and max(abs(v-x) for _,v,_ in pts[i:j+1])<=.065:
                k=2
            else:
                continue
            # Prefer uncut endpoints and comparable durations, independent of model output.
            rank=(min(b[0],c[0],1-b[2],1-c[2])>.01,-abs(u-t-60),abs(dx) if k<2 else -abs(dx),-t)
            if chosen[k] is None or rank>chosen[k][0]:
                chosen[k]=(rank,dict(span=[t,u],boxes=[b,c]))
    if all(chosen):
        return [q[1] for q in chosen]


def candidates(pool):
    possible={k:[] for k in sum(FAMILIES,())}
    for n,r in pool.items():
        if r['metadata']['is_camera_moving']:
            continue
        c=Counter(o['label'] for o in r['object_tracking'])
        for o in r['object_tracking']:
            q=o['label']
            if q in possible and c[q]==1:
                series=triplet(o,r['metadata']['num_frames'])
                if series:
                    possible[q].append((n,series))
    return possible


def build(train,valid):
    from itertools import permutations
    used=set()
    orders=list(permutations(range(3)))
    parts={}
    seen={t[0] for group in load(Path('examples/correctness/plan.json'))['inputs'].values()
          for row in group for t in row[3]}
    for phase in ('dev','fit','confirm'):
        if phase!='fit':
            pool=candidates(valid if phase=='confirm' else train)
            print(phase,'available',{k:len(v) for k,v in pool.items()},flush=True)
        rows=[]
        # Reserve item sources before selecting the more numerous person sources.
        for family in (2,1,0):
            choices=sorted((i,key(n),n,q,series) for q in FAMILIES[family]
                           for i,(n,series) in enumerate(sorted(pool[q],key=lambda v:key(v[0]))) if n not in used)
            need=N[phase][family]
            j=0
            for _,_,n,q,series in choices:
                if j==need:
                    break
                if n in used:
                    continue
                used.add(n)
                template=PHASES.index(phase)+(j%3 if phase=='confirm' else 0)
                menu=PHASES.index(phase)+(j%2 if phase=='confirm' else 0)
                order=orders[j%6]
                # Do not present the three answers in a fixed sequence to the runner.
                series=sorted(series,key=lambda x:key(str(x['span'])+n))
                rows.append(dict(name=n,group=family,noun=q,clips=series,order=list(order),
                                 question=QUESTIONS[template].format(q),options=[MENUS[menu][a] for a in order]))
                j+=1
            check(j==need,'Too few sources in group '+str(family))
        parts[phase]=sorted(rows,key=lambda r:key('run/'+r['name']))
        stems={stem_id(r['question']) for r in rows}
        check(not seen&stems,'Repeated stem')
        seen.update(stems)
    return parts


def fetch(rows,training):
    z=TrainingArchive() if training else Videos()
    with ZipFile(z) as f:
        info={Path(e.filename).stem:e for e in f.infolist() if e.filename.endswith('.mp4')}
    folder=ROOT/'video'
    folder.mkdir(parents=True,exist_ok=True)
    def one(r):
        n=r['name']
        p=folder/(n+'.mp4')
        e=info[n]
        data=p.read_bytes() if p.exists() else member(z.url,e)
        check(crc32(data)==e.CRC and len(data)==e.file_size,'CRC mismatch')
        if not p.exists():
            tmp=p.with_suffix('.part')
            tmp.write_bytes(data)
            tmp.replace(p)
    print('raw bytes',sum(info[r['name']].file_size for r in rows),flush=True)
    with ThreadPoolExecutor(8) as workers:
        for i,_ in enumerate(workers.map(one,rows),1):
            if i%12==0:
                print(i,'/',len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fetch',action='store_true')
    a=p.parse_args()
    path=ROOT/'triples.json'
    if a.fetch:
        data=load(path)
        fetch(data['dev']+data['fit'],True)
        fetch(data['confirm'],False)
    else:
        data=build(*pools())
        if path.exists():
            check(data==load(path),'Triplets changed')
        else:
            dump(path,data)
