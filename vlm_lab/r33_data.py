"""Natural opposite-label image pairs with disjoint images and normalized stems."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,crc32
import copy,io,threading,time
import requests
from PIL import Image
from .gqa import Archive,ROOT as GQA
from .sealed import prior
from .r32_data import load,check,lock,picture,ROOT as LAST

ROOT=Path('data/r33')
OUT=Path('runs/r33')
PUBLIC=Path('examples/selective')
GROUPS=('attr','obj','rel')
N={'dev':32,'confirm':192}


def key(s):
    return sha256(('r33/pair/'+s).encode()).hexdigest()


def norm(s):
    return ''.join(c for c in s.casefold() if c.isalnum())


def history():
    past=prior()+load(GQA/'final/queries.json')+load(Path('data/r27/image/queries.json'))
    old={r['image']:r['sha256'] for r in past}
    old.update({r['name']:r['sha'] for rows in load(LAST/'image.json')['parts'].values() for r in rows})
    check(len(old)==len(set(old.values()))==1784,'Incomplete history')
    return old


def candidates(old):
    q=load(GQA/'val_balanced_questions.json')
    seen={norm(r['question']) for r in q.values() if r['imageId'] in old}
    grouped=defaultdict(lambda:[[],[]])
    for i,r in q.items():
        g=r['types']['semantic']
        if g in GROUPS and r['answer'] in ('yes','no') and r['imageId'] not in old and norm(r['question']) not in seen:
            y=int(r['answer']=='yes')
            grouped[(r['question'],g)][y].append(dict(name=r['imageId'],qid=i,y=y))
    series=[]
    for (stem,g),sides in grouped.items():
        if not all(sides):
            continue
        choices=[min(v,key=lambda r:key('image/'+r['name']+'/'+r['qid'])) for v in sides]
        if choices[0]['name']==choices[1]['name']:
            continue
        series.append(dict(question=stem,group=GROUPS.index(g),images=sorted(choices,key=lambda r:key('order/'+r['name']))))
    return sorted(series,key=lambda r:key('stem/'+r['question'])),seen


def downloader():
    archive=Archive('images.zip')
    with ZipFile(archive) as z:
        lookup={Path(e.filename).stem:e for e in z.infolist() if e.filename.endswith('.jpg')}
    local=threading.local()
    def get(name):
        p=ROOT/(name+'.jpg')
        info=lookup[name]
        if not p.exists():
            if not hasattr(local,'http'):
                local.http=requests.Session()
            first=info.header_offset
            last=min(info._end_offset,first+4096+info.compress_size)-1
            for j in range(12):
                try:
                    with local.http.get(archive.url,headers={'Range':f'bytes={first}-{last}'},
                                        stream=True,timeout=(15,50)) as resp:
                        if resp.status_code!=206:
                            raise IOError(str(resp.status_code))
                        buf=resp.content
                    item=copy.copy(info)
                    item.header_offset=0
                    item._end_offset-=first
                    with ZipFile(io.BytesIO(),'w') as reader:
                        reader.fp=io.BytesIO(buf)
                        raw=reader.read(item)
                    check(crc32(raw)==info.CRC,'Archive error')
                    p.write_bytes(raw)
                    break
                except (OSError,requests.RequestException):
                    if j==11:
                        raise
                    time.sleep(min(12,2**j))
        data=p.read_bytes()
        check(crc32(data)==info.CRC and len(data)==info.file_size,'Image CRC')
        return sha256(data).hexdigest(),picture(p)
    return get


def prepare():
    ROOT.mkdir(exist_ok=True,parents=True)
    old=history()
    paths={p.stem:p for base in (GQA,Path('data/r27/image'),LAST/'image') for p in base.rglob('*.jpg')}
    pool,seen=candidates(old)
    print('Pool',len(pool),'excluded stems',len(seen),flush=True)
    sig=[picture(paths[n]) for n in sorted(old)]
    used=set(old)
    files=set(old.values())
    audit=dict(old=len(old),stems=len(seen),screened=len(sig),excluded=0,minimum=64)
    it=iter(pool)
    get=downloader()
    with ThreadPoolExecutor(3) as ex:
        for phase,count in N.items():
            rows=[]
            while len(rows)<count:
                batch=[]
                temp=used.copy()
                for r in it:
                    names={x['name'] for x in r['images']}
                    if names&temp or norm(r['question']) in seen:
                        continue
                    batch.append(r)
                    temp.update(names)
                    if len(batch)==min(32,count-len(rows)):
                        break
                check(batch,'Insufficient disjoint pairs')
                jobs=[(r,[ex.submit(get,a['name']) for a in r['images']]) for r in batch]
                for r,jobs2 in jobs:
                    (a,x),(b,y)=[f.result() for f in jobs2]
                    dist=min([(x^y).bit_count()]+[(s^v).bit_count() for s in (x,y) for v in sig])
                    stem=norm(r['question'])
                    if len({a,b}-files)!=2 or dist<=3 or stem in seen:
                        audit['excluded']+=1
                        continue
                    sig.extend([x,y])
                    files.update([a,b])
                    seen.add(stem)
                    audit['minimum']=min(audit['minimum'],dist)
                    for im,h in zip(r['images'],(a,b)):
                        used.add(im['name'])
                        im['sha']=h
                    rows.append(r)
                    if len(rows)%8==0:
                        print(phase,len(rows),audit['minimum'],flush=True)
            check({r['group'] for r in rows}==set(range(3)),'Missing task')
            lock(ROOT/(phase+'.json'),rows)
            records=[dict(stem=key(norm(r['question'])),group=r['group'],
                          sources=[dict(source=key(im['name']),sha=im['sha'],qid=key(im['qid']),y=im['y'])
                                   for im in r['images']]) for r in rows]
            lock(PUBLIC/(phase+'_inputs.json'),dict(rows=records,screen=dict(audit)))
            print(phase,'sealed',audit,flush=True)


def read(phase):
    rows=load(ROOT/(phase+'.json'))
    meta=load(PUBLIC/(phase+'_inputs.json'))['rows']
    for r,m in zip(rows,meta,strict=True):
        check(key(norm(r['question']))==m['stem'] and r['group']==m['group'],'Stem or group drift')
        for im,t in zip(r['images'],m['sources'],strict=True):
            check(dict(source=key(im['name']),sha=im['sha'],qid=key(im['qid']),y=im['y'])==t,'Source drift')
    return rows


def open_image(im):
    raw=(ROOT/(im['name']+'.jpg')).read_bytes()
    check(sha256(raw).hexdigest()==im['sha'],'Image changed')
    return Image.open(io.BytesIO(raw)).convert('RGB')


if __name__=='__main__':
    prepare()
