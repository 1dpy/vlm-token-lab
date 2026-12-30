"""Portable replay from de-identified question-level scores. No ML stack or media."""
import argparse
from pathlib import Path
import numpy as np
from .r27_results import check,load,lines,dump,fingerprint

PUBLIC=Path('examples/content')
METHODS=('full','drop','stats','kept','mass','fusion')
SIZES={'image':(384,96,256),'video':(256,64,192)}


def paired(hits,counts):
    """Sample whole independent sources; preserve within-source question counts."""
    rng=np.random.default_rng(3201)
    draws=[]
    total=hits.sum(0)
    diff=hits[:,-1:]-hits
    for _ in range(20):
        idx=rng.integers(len(hits),size=(500,len(hits)))
        draws.append(diff[idx].sum(1)/counts[idx].sum(1)[:,None])
    intervals=np.percentile(np.vstack(draws),[2.5,97.5],axis=0)
    return {m:dict(pp=float(100*(total[-1]-total[j])/counts.sum()),
                   ci=(100*intervals[:,j]).tolist()) for j,m in enumerate(METHODS[:-1])}


def summary(rows,seen,subset=None):
    counts=[]
    hits=[]
    fixed=np.zeros(len(METHODS),dtype=int)
    broken=fixed.copy()
    for r in rows:
        selected=[]
        for q in r['items']:
            fresh=q['stem'] not in seen
            if subset is not None and (('fresh' if fresh else 'repeat') if isinstance(subset,str)
                                       else q['group'])!=subset:
                continue
            selected.append([int(np.argmax(q['z'][m]))==q['y'] for m in METHODS])
        if selected:
            h=np.array(selected)
            fixed+=(~h & h[:,-1:]).sum(0)
            broken+=(h & ~h[:,-1:]).sum(0)
            counts.append(len(h))
            hits.append(h.sum(0))
    if not counts:
        return dict(n=0,sources=0)
    counts=np.array(counts)
    hits=np.stack(hits)
    result=dict(n=int(counts.sum()),sources=len(counts),hits=dict(zip(METHODS,hits.sum(0).tolist())),
                fixed=dict(zip(METHODS,fixed.tolist())),broken=dict(zip(METHODS,broken.tolist())))
    if subset in (None,'fresh','repeat'):
        result['delta']=paired(hits,counts)
    return result


def speed(times,refs):
    check(len(times)==24,'Wrong timing sample')
    for t,r in zip(times,refs[:24],strict=True):
        check(t['source']==r['source'] and set(t['times'])==set(METHODS),'Timing source')
    values=np.asarray([[r['times'][m] for m in METHODS] for r in times])
    check(values.shape==(24,6,3) and np.isfinite(values).all() and values.min()>0,'Bad timings')
    med=np.median(values,axis=-1)
    return dict(ms=dict(zip(METHODS,np.median(med,axis=0).tolist())),
                relative=float(100*np.median(med[:,-1]/med[:,1]-1)),calls=int(values.size))


def decision(allq,fresh,s):
    d=allq['delta']
    return bool(d['kept']['pp']>=2 and d['kept']['ci'][0]>0
                and min(d[k]['pp'] for k in ('drop','stats','mass'))>0
                and fresh['n'] and fresh['delta']['kept']['pp']>=0 and s['relative']<=10)


def verify_mode(mode):
    plan=load(PUBLIC/(mode+'_plan.json'))
    p=PUBLIC/(mode+'_training.json')
    train=load(p)
    check(fingerprint(p)==plan['training'] and train['digest']==plan['digest'],'Training mismatch')
    check(plan['protocol']==fingerprint(Path('docs/32-protocol.md')),'Protocol changed')
    for k,h in plan['code'].items():
        check(h==fingerprint(Path(__file__).with_name(k+'.py')),'Code drift '+k)
    tag=''.join(fingerprint(Path(__file__).with_name(n+'.py')) for n in
                ['content_fusion','r32_cache','correctness','media','retention','replay_runner','replay_kernels'])
    from hashlib import sha256
    check(sha256(('r32/content/'+tag).encode()).hexdigest()==plan['stamp'],'Feature code drift')
    rows=lines(PUBLIC/(mode+'.jsonl'))
    parts=[train['fit'],train['dev'],rows]
    check(tuple(map(len,parts))==SIZES[mode],'Wrong sources')
    check([[r['source'],r['sha'],r['frames']] for r in rows]==[v[:3] for v in plan['sources']],'Order')
    for k in ('source','sha','frames'):
        check(len({r[k] for part in parts for r in part})==sum(SIZES[mode]),'Overlap '+k)
    image=mode=='image'
    check(plan['screen']['minimum']>(3 if image else 25),'Near copy')
    for part in parts:
        for r in part:
            check(3<=len(r['items'])<=(5 if image else 6),'Questions per source')
            for q in r['items']:
                check(q['n']==(22 if image else 176) and 0<=q['y']<(2 if image else 3),'Bad label or budget')
                if part is rows:
                    z=np.array([q['z'][m] for m in METHODS])
                    check(z.shape==(6,2 if image else 3) and np.isfinite(z).all(),'Bad outputs')
    for m,a in train['selection'].items():
        check(a['index']==min(range(4),key=lambda i:(a['loss'][i],-i)),'Development selection')
    seen={q['stem'] for part in parts[:2] for r in part for q in r['items']}
    allq,fresh,repeat=(summary(rows,seen,k) for k in [None,'fresh','repeat'])
    groups={str(g):summary(rows,seen,g) for g in (range(4) if image else range(4,8))}
    check(sum(g['n'] for g in groups.values())==fresh['n']+repeat['n']==allq['n'],'Incomplete split')
    s=speed(load(PUBLIC/(mode+'_times.json')),rows)
    t=np.array([q['y'] for r in train['dev'] for q in r['items']])
    return dict(all=allq,fresh=fresh,repeat=repeat,groups=groups,speed=s,
                fit=sum(len(r['items']) for r in train['fit']),dev=len(t),
                dev_hits={m:int((np.argmax(z,axis=1)==t).sum()) for m,z in train['scores'].items()},
                passed=decision(allq,fresh,s))


def verify(build=False):
    result={m:verify_mode(m) for m in SIZES}
    result['adopt']=all(r['passed'] for r in result.values())
    p=PUBLIC/'summary.json'
    if build and not p.exists():
        dump(p,result)
    check(load(p)==result,'R32 summary changed')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    s=verify(parser.parse_args().build)
    for k in SIZES:
        for h in ('all','fresh','repeat'):
            x=s[k][h]
            print(k,h,x['n'],x.get('hits'),x.get('delta',{}).get('kept'))
        print(k,s[k]['speed'])
    print('R32 adopt:',s['adopt'])
