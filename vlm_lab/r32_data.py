"""Media-disjoint original questions. No model is loaded during selection."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,crc32
import numpy as np
from PIL import Image
from .gqa import Archive,member
from .r30_data import annotations,Videos,history,key as id30,stem_id
from .r31_data import key as id31,load,dump,check
from .r31_audit import signature

ROOT=Path('data/r32')
OUT=Path('runs/r32')
PUBLIC=Path('examples/content')
PHASES=('fit','dev','confirm')
SIZES={'image':[384,96,256],'video':[256,64,192]}


def key(s):
    return sha256(('r32/content/'+s).encode()).hexdigest()


def images():
    from .sealed import prior,ROOT as gqa
    old=prior()+load(gqa/'final/queries.json')+load(Path('data/r27/image/queries.json'))
    used={r['image'] for r in old}
    check(len(used)==1048,'GQA history')
    pool=defaultdict(list)
    for i,q in load(gqa/'val_balanced_questions.json').items():
        n=q['imageId']
        if n in used or q['answer'] not in ('yes','no'):
            continue
        menu=['yes','no'][::1 if int(key(i),16)%2 else -1]
        pool[n].append(dict(question=q['question'],options=menu,answer_id=menu.index(q['answer']),
                            area=q['types']['semantic'],id=i))
    paths={p.stem:p for folder in (gqa,Path('data/r27/image')) for p in folder.rglob('*.jpg')}
    past=[picture(paths[n]) for n in sorted(used)]
    entries=[dict(name=n,questions=sorted(pool[n],key=lambda q:key(q['id']))[:5])
             for n in sorted(pool,key=key) if len(pool[n])>=3]
    return entries,{r['sha256'] for r in old},set(),past


def picture(p):
    with Image.open(p) as im:
        return signature([np.asarray(im.convert('RGB'))])


def videos():
    old={s[0] for k in ('dev','confirm') for r in load(Path('examples/counterfactual')/(k+'_inputs.json'))['rows']
         for s in r['sources']}
    used={r['source'] for k in PHASES for r in load(Path('examples/balance')/(k+'_inputs.json'))['rows']}
    files,frames=history()
    past=[]
    for p in [Path('runs/r30/historical.json')]+[Path('runs',v,k+'_local.json') for v in ('r30','r31')
                                                 for k in PHASES if v=='r31' or k!='fit']:
        past.extend(int(x,16) for x in load(p))
    for k in ('dev','confirm'):
        for r in load(Path('examples/counterfactual')/(k+'_inputs.json'))['rows']:
            for _,f,h in r['sources']:
                files.add(f)
                frames.add(h)
            frames.add(r['second'])
    for k in PHASES:
        for r in load(Path('examples/balance')/(k+'_inputs.json'))['rows']:
            files.add(r['video'])
            frames.update(r['frames'])
    check(len(files)==4196 and len(past)==2118,'Video history')
    pool=annotations()
    entries=[]
    for n in sorted(pool,key=key):
        if id30(n) in old or id31(n) in used:
            continue
        qs=[q for q in pool[n]['mc_question'] if len(q['options'])==len(set(q['options']))==3
            and all(o.strip() for o in q['options'])]
        if len(qs)>=3:
            entries.append(dict(name=n,questions=qs[:6]))
    return entries,files,frames,past


def lock(p,x):
    if p.exists():
        check(load(p)==x,'Input drift '+str(p))
    else:
        dump(p,x)


def build(mode):
    from .change_frames import sample
    image=mode=='image'
    folder=ROOT/mode
    folder.mkdir(parents=True,exist_ok=True)
    pool,files,frames,past=images() if image else videos()
    print(mode,'available',len(pool),'history',len(past),flush=True)
    archive=Archive('images.zip') if image else Videos()
    ext='.jpg' if image else '.mp4'
    with ZipFile(archive) as z:
        info={Path(e.filename).stem:e for e in z.infolist() if e.filename.endswith(ext)}
    import threading,time,requests
    local=threading.local()
    def picture_bytes(e):
        import io,copy
        if not hasattr(local,'session'):
            local.session=requests.Session()
        first=e.header_offset
        last=min(e._end_offset,first+4096+e.compress_size)-1
        for trial in range(10):
            try:
                with local.session.get(archive.url,headers={'Range':f'bytes={first}-{last}'},
                                       timeout=(12,45),stream=True) as res:
                    if res.status_code!=206:
                        raise IOError(str(res.status_code))
                    data=res.content
                    check(len(data)==last-first+1,'Partial member')
                x=copy.copy(e)
                x.header_offset=0
                x._end_offset-=first
                with ZipFile(io.BytesIO(),'w') as reader:
                    reader.fp=io.BytesIO(data)
                    return reader.read(x)
            except (OSError,requests.RequestException) as err:
                if trial==9:
                    raise
                time.sleep(min(10,2**trial))
    def obtain(r):
        p=folder/(r['name']+ext)
        e=info[r['name']]
        blob=p.read_bytes() if p.exists() else (picture_bytes(e) if image else member(archive.url,e))
        check(len(blob)==e.file_size and crc32(blob)==e.CRC,'CRC')
        h=sha256(blob).hexdigest()
        if not p.exists():
            p.write_bytes(blob)
        if image:
            return h,h,picture(p)
        dest=p.with_suffix('.npz')
        if not dest.exists():
            x,t=sample(blob)
            tmp=dest.with_suffix('.tmp.npz')
            np.savez(tmp,frames=x,times=t,sha=h)
            tmp.replace(dest)
        with np.load(dest,allow_pickle=False) as f:
            check(str(f['sha'])==h,'Video cache')
            x=f['frames']
        return h,sha256(x.tobytes()).hexdigest(),signature(x)
    out={} if image else {k:load(Path('data/r29')/(k+'.json')) for k in PHASES[:2]}
    audit=dict(old=len(files),screened=len(past),excluded=0,minimum=64 if image else 512)
    i=0
    with ThreadPoolExecutor(3 if image else 8) as workers:
        for phase,n in zip(PHASES,SIZES[mode]):
            if phase in out:
                continue
            rows=[]
            while len(rows)<n:
                batch=pool[i:i+n-len(rows)]
                check(len(batch)>0,'Empty pool')
                i+=len(batch)
                for r,(h,s,sig) in zip(batch,workers.map(obtain,batch),strict=True):
                    dist=min((sig^v).bit_count() for v in past)
                    if h in files or s in frames or dist<=(3 if image else 25):
                        audit['excluded']+=1
                        continue
                    files.add(h)
                    frames.add(s)
                    past.append(sig)
                    audit['minimum']=min(audit['minimum'],dist)
                    rows.append(dict(**r,sha=h,frames=s))
                    if len(rows)%32==0:
                        print(phase,len(rows),audit,flush=True)
            out[phase]=rows
            lock(ROOT/(mode+'_'+phase+'.json'),rows)
    lock(ROOT/(mode+'.json'),dict(parts=out,audit=audit))
    print(mode,audit,[sum(len(r['questions']) for r in rows) for rows in out.values()])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=SIZES)
    build(parser.parse_args().mode)
