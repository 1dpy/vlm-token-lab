"""Independent source/label and numerical audit for R36."""
import argparse
from collections import Counter
from hashlib import sha256
from math import comb
import re
from statistics import median

import numpy as np
from .r36_data import ROOT, PUBLIC, GQA, history, load, read, check


def sources():
    from .axis_evidence import roles
    past = history()
    data = load(GQA/'val_balanced_questions.json')
    normalize = lambda q: ''.join(c for c in q.casefold() if c.isalnum())
    stems = {normalize(v['question']) for v in data.values() if v['imageId'] in past}
    check(len(stems)==37379, 'History')
    names, files, qids = set(past), set(past.values()), set()
    counts = Counter()
    sizes = load(PUBLIC/'spans.json')
    groups = ('above','below','left','right','top','bottom','left of','right of','','')
    semantic = ['rel']*2+['attr']*4+['rel']*2+['attr','obj']
    for x, size in zip(read(),sizes,strict=True):
        name = x['name']
        meta = data[x['qid']]
        q = meta['question']
        g = x['group']
        check(name not in names and normalize(q) not in stems and x['qid'] not in qids,'Repeated sample')
        check(meta['imageId']==name and meta['answer']==('yes' if x['y'] else 'no') and
              q==x['question'] and meta['types']['semantic']==semantic[g],'Source mismatch')
        terms = list(re.finditer(r'\b(?:left of|right of|above|below|left|right|top|bottom)\b',q,re.I))
        if g<8:
            check(len(terms)==1 and terms[0].group().lower()==groups[g],'Unexpected direction')
            check(len(roles(q,terms[0])[1])==size,'Unstable split')
        else:
            check(not terms and size==0,'Unexpected control')
        h = sha256((ROOT/(name+'.jpg')).read_bytes()).hexdigest()
        check(h==x['sha'] and h not in files,'Repeating or changed bytes')
        names.add(name)
        qids.add(x['qid'])
        stems.add(normalize(q))
        files.add(h)
        counts[(g,x['y'])]+=1
    check(counts==Counter({(g,y):n for g,n in enumerate([32,32,12,12,12,12,64,64,12,12])
                           for y in range(2)}),'Strata')
    print('528 raw labels, directions, lexical counts, stems and image digests verified')


def quick_ci(seq, strata, seed, middle):
    # Independent integer indexing and aggregation, preserving stratum sizes.
    rng=np.random.default_rng(seed)
    blocks=[]
    for s in sorted(set(strata)):
        x=np.asarray([v for v,t in zip(seq,strata,strict=True) if t==s])
        blocks.append(x[rng.integers(len(x),size=(10000,len(x)))])
    a=np.hstack(blocks)
    samples=np.quantile(a,.5,axis=1) if middle else 100*a.sum(1)/a.shape[1]
    return np.quantile(samples,(.025,.975))


def audit():
    raw=load(PUBLIC/'confirm.json')
    meta=load(PUBLIC/'inputs.json')['rows']
    report=load(PUBLIC/'summary.json')
    check(len(raw)==len(meta)==528,'Size')
    for x,d in zip(meta,raw,strict=True):
        check(x['sha']==d['sha'],'Record order')
        for k in ['axis','r34','roles']:
            keep=d['scores'][k]['idx']
            check(len(set(keep))==32 and set(d['anchors'])<=set(keep),'Budget')
            if keep==d['scores']['axis']['idx']:
                check(all(d['scores'][k][a]==d['scores']['axis'][a] for a in ('z','counts')),
                      'The same positions gave different answers or fusion counts')
        if x['group']>=8:
            check(d['scores']['r34']==d['scores']['axis']==d['scores']['roles'],'Unrelated case')
    groups=[[0,1,6,7],[6,7],[0,1],[2,3,4,5],list(range(8)),[8,9]]
    for g,k in zip(groups,['relations','horizontal','vertical','position','directions','control'],strict=True):
        obj=report['groups'][k]
        ids=[j for j,r in enumerate(meta) if r['group'] in g]
        layers=[(meta[i]['group'],meta[i]['y']) for i in ids]
        hits={}
        for m in ('full','roles','axis','r34'):
            z=[raw[i]['scores'][m]['z'] for i in ids]
            hits[m]=[int(a.index(max(a))==meta[i]['y']) for i,a in zip(ids,z,strict=True)]
            check(sum(hits[m])==obj['stats'][m]['hits'],'Wrong hits')
        for key,cmp in obj['delta'].items():
            a,b=key.split('-')
            d=[x-y for x,y in zip(hits[a],hits[b],strict=True)]
            w,l=d.count(1),d.count(-1)
            check((w,l)==(cmp['fixed'],cmp['broken']),'Wrong flips')
            prob=min(1, sum(comb(w+l,i) for i in range(w+l+1) if i<=min(w,l))*2/(2**(w+l)))
            check(abs(prob-cmp['p'])<1e-10 and abs(100*sum(d)/len(d)-cmp['pp'])<1e-8,'Test statistic')
            check(np.allclose(quick_ci(d,layers,3601,False),cmp['ci']),'Uncertainty')
    print('528 predictions per arm, 30 paired contrasts, exact tests and strata verified')
    timings=load(PUBLIC/'times.json')
    index={x['sha']:(x['group'],x['y']) for x in meta}
    layers=[index[x['sha']] for x in timings]
    check(Counter(layers)==Counter({(g,y):4 if g<2 else 8 for g in (0,1,6,7) for y in range(2)}),'Speed strata')
    check(len({x['sha'] for x in timings})==48 and all(x['checked']==9 for x in timings),'Calls')
    for key,cmp in report['speed']['delta'].items():
        a,b=key.split('-')
        d=[100-100*median(x['ms'][a])/median(x['ms'][b]) for x in timings]
        check(abs(median(d)-cmp['pct'])<1e-8 and np.allclose(quick_ci(d,layers,3602,True),cmp['ci']),'Time contrast')
    print('432 checked calls and three paired speed intervals verified')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--sources',action='store_true')
    if parser.parse_args().sources:
        sources()
    else:
        audit()
