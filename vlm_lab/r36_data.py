"""One new GQA image and one native yes/no question per statistical unit."""
import argparse
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import re

from . import r35_data as prior
from .r33_data import GQA, LAST, check, picture, key, load, lock, norm

ROOT = Path('data/r36')
OUT = Path('runs/r36')
PUBLIC = Path('examples/axis')
PATTERN = re.compile(r'\b(left of|right of|above|below|left|right|top|bottom)\b', re.I)
RULES = (('above','rel',32),('below','rel',32),
         ('left','attr',12),('right','attr',12),('top','attr',12),('bottom','attr',12),
         ('left of','rel',64),('right of','rel',64),('none','attr',12),('none','obj',12))
SIZES = [count for _,_,count in RULES]
N = sum(SIZES)*2
PRIMARY = (0,1,6,7)
UNARY = (2,3,4,5)


def direction(q):
    matches = list(PATTERN.finditer(q))
    return matches[0] if len(matches)==1 else None


def identity(x):
    return sha256(('36/axis/'+x).encode()).hexdigest()


def history():
    old = prior.history()
    for r in prior.read():
        for x in r['images']:
            old[x['name']] = x['sha']
    check(len(old)==len(set(old.values()))==2808, 'Past images')
    return old


def build_pool(old):
    q = load(GQA/'val_balanced_questions.json')
    seen = {norm(r['question']) for r in q.values() if r['imageId'] in old}
    check(len(seen)==37379, 'Past questions')
    pools = defaultdict(list)
    codes = {(a,b):i for i,(a,b,n) in enumerate(RULES)}
    for qid,r in q.items():
        name, stem = r['imageId'], r['question']
        if name in old or r['answer'] not in ('yes','no') or norm(stem) in seen:
            continue
        matches = PATTERN.findall(stem.lower())
        if len(matches)>1 or re.search(r'\b(under|over|beneath|behind|in front of)\b',stem.lower()):
            continue
        group = codes.get((matches[0] if matches else 'none',r['types']['semantic']))
        if group is None:
            continue
        y = int(r['answer']=='yes')
        pools[group,y].append(dict(name=name,qid=qid,question=stem,y=y,group=group))
    for pool in pools.values():
        pool.sort(key=lambda x:identity('order/'+x['qid']))
    return pools, seen


def record(x):
    return dict(source=key(x['name']), qid=key(x['qid']), sha=x['sha'],
                stem=key(norm(x['question'])), y=x['y'], group=x['group'])


def prepare(offline=False):
    ROOT.mkdir(exist_ok=True,parents=True)
    old = history()
    pools,seen = build_pool(old)
    paths = {p.stem:p for base in (GQA,Path('data/r27/image'),LAST/'image',prior.pairs.ROOT,
                                  prior.last.ROOT,prior.ROOT) for p in base.rglob('*.jpg')}
    sig = [picture(paths[name]) for name in old]
    used,files = set(old),set(old.values())
    screen = dict(old=len(used), stems=len(seen), minimum=64, excluded=0,
                  candidates=[[len(pools[g,y]) for y in (0,1)] for g in range(len(RULES))])
    print('Preflight',screen,flush=True)
    def offline_read(name):
        path = ROOT/(name+'.jpg')
        return sha256(path.read_bytes()).hexdigest(),picture(path)
    orig = prior.pairs.ROOT
    rows = []
    try:
        prior.pairs.ROOT = ROOT
        get = offline_read if offline else prior.pairs.downloader()
        with ThreadPoolExecutor(4) as ex:
            for g,size in enumerate(SIZES):
                pool = [iter(pools[g,y]) for y in (0,1)]
                need = [size,size]
                while sum(need):
                    jobs = []
                    names,stems = set(),set()
                    # Interleave labels within each direction. The first accepted
                    # item owns its image and stem for the rest of the cohort.
                    for i in range(max(need)):
                        for y in (0,1):
                            if i>=need[y]:
                                continue
                            item = next((r for r in pool[y] if r['name'] not in used and r['name'] not in names
                                        and norm(r['question']) not in seen and norm(r['question']) not in stems),None)
                            check(item is not None, 'Insufficient disjoint images in '+str((g,y)))
                            names.add(item['name'])
                            stems.add(norm(item['question']))
                            jobs.append((item,ex.submit(get,item['name'])))
                    for r,future in jobs:
                        h,u = future.result()
                        minimum = min((u^v).bit_count() for v in sig)
                        if minimum<=3 or h in files:
                            screen['excluded']+=1
                            continue
                        screen['minimum']=min(screen['minimum'],minimum)
                        sig.append(u)
                        files.add(h)
                        used.add(r['name'])
                        seen.add(norm(r['question']))
                        need[r['y']]-=1
                        rows.append(dict(r,sha=h))
                        if len(rows)%16==0:
                            print('Accepted',len(rows),N,flush=True)
    finally:
        prior.pairs.ROOT = orig
    rows.sort(key=lambda x:identity('run/'+x['qid']))
    lock(ROOT/'confirm.json',rows)
    lock(PUBLIC/'inputs.json',dict(screen=screen, rows=list(map(record,rows))))
    print('Sealed',len(rows),screen)


def read():
    rows = load(ROOT/'confirm.json')
    check(len(rows)==N and list(map(record,rows))==load(PUBLIC/'inputs.json')['rows'],'Manifest')
    return rows


def timed_indices(meta):
    counts = Counter()
    result = []
    for i,r in enumerate(meta):
        g,y = r['group'],r['y']
        if g in PRIMARY and counts[g,y]<SIZES[g]//8:
            counts[g,y]+=1
            result.append(i)
    check(len(result)==48, 'Timing balance')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--offline',action='store_true')
    prepare(parser.parse_args().offline)
