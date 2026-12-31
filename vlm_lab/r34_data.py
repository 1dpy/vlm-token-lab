"""New, opposite-answer GQA pairs for a locked implementation check."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
from io import BytesIO
from PIL import Image

from . import r33_data as prev
from .r33_data import GQA,LAST,check,picture,load,lock,key,norm

ROOT=Path('data/r34')
OUT=Path('runs/r34')
PUBLIC=Path('examples/latency')
N=96


def record(r):
    return dict(stem=key(norm(r['question'])),group=r['group'],
                sources=[dict(source=key(x['name']),qid=key(x['qid']),sha=x['sha'],y=x['y']) for x in r['images']])


def history():
    old=prev.history()
    for phase in ('dev','confirm'):
        for r in prev.read(phase):
            for im in r['images']:
                old[im['name']]=im['sha']
    check(len(old)==len(set(old.values()))==2232,'History mismatch')
    return old


def prepare():
    ROOT.mkdir(exist_ok=True,parents=True)
    old=history()
    pool,seen=prev.candidates(old)
    paths={p.stem:p for base in (GQA,Path('data/r27/image'),LAST/'image',prev.ROOT) for p in base.rglob('*.jpg')}
    sig=[picture(paths[n]) for n in old]
    names=set(old)
    hashes=set(old.values())
    screen=dict(old=len(old),stems=len(seen),minimum=64,excluded=0,candidates=len(pool))
    print('Eligible',screen,flush=True)
    check(len(pool)>=N,'Insufficient pairs')
    original=prev.ROOT
    try:
        # The shared archive reader resolves its target directory at call time.
        prev.ROOT=ROOT
        get=prev.downloader()
        rows=[]
        it=iter(pool)
        with ThreadPoolExecutor(3) as ex:
            while len(rows)<N:
                todo=[]
                tmp=names.copy()
                for r in it:
                    ids={u['name'] for u in r['images']}
                    if ids&tmp or norm(r['question']) in seen:
                        continue
                    tmp.update(ids)
                    todo.append((r,[ex.submit(get,u['name']) for u in r['images']]))
                    if len(todo)==min(12,N-len(rows)):
                        break
                check(todo,'Not enough disjoint pairs')
                for r,jobs in todo:
                    (a,x),(b,y)=[f.result() for f in jobs]
                    dist=min([(x^y).bit_count()]+[(s^v).bit_count() for s in (x,y) for v in sig])
                    stem=norm(r['question'])
                    if len({a,b}-hashes)!=2 or dist<=3 or stem in seen:
                        screen['excluded']+=1
                        continue
                    screen['minimum']=min(dist,screen['minimum'])
                    sig.extend((x,y))
                    hashes.update((a,b))
                    seen.add(stem)
                    for t,h in zip(r['images'],(a,b)):
                        t['sha']=h
                        names.add(t['name'])
                    rows.append(r)
                print(len(rows),N,flush=True)
    finally:
        prev.ROOT=original
    lock(ROOT/'confirm.json',rows)
    lock(PUBLIC/'inputs.json',dict(screen=screen,rows=list(map(record,rows))))
    print(screen)


def read():
    rows=load(ROOT/'confirm.json')
    check(len(rows)==N and list(map(record,rows))==load(PUBLIC/'inputs.json')['rows'],'Input drift')
    return rows


def image(im):
    raw=(ROOT/(im['name']+'.jpg')).read_bytes()
    check(sha256(raw).hexdigest()==im['sha'],'Image drift')
    return Image.open(BytesIO(raw)).convert('RGB')


if __name__=='__main__':
    prepare()
