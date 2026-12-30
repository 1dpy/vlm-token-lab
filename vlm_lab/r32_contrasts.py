"""Secondary decomposition. Reuse the fixed predictions, never fit or select a method."""
import argparse
import numpy as np
from .r32_results import PUBLIC,load,lines,dump,check,SIZES

PAIRS=(('stats','drop'),('kept','drop'),('mass','kept'),('fusion','mass'),('fusion','kept'))


def compare(rows,seen,subset):
    pairs=[]
    for r in rows:
        group=[]
        for q in r['items']:
            if subset!='all' and (q['stem'] in seen)!=(subset=='repeat'):
                continue
            hit={k:int(np.argmax(z)==q['y']) for k,z in q['z'].items()}
            group.append([hit[a]-hit[b] for a,b in PAIRS])
        if group:
            pairs.append(np.asarray(group))
    delta=np.stack([x.sum(0) for x in pairs])
    counts=np.array(list(map(len,pairs)))
    raw=np.vstack(pairs)
    rng=np.random.default_rng(3201)
    pool=[]
    for i in range(20):
        k=rng.integers(len(pairs),size=(500,len(pairs)))
        pool.append(delta[k].sum(1)/counts[k].sum(1)[:,None])
    bounds=100*np.quantile(np.vstack(pool),[.025,.975],axis=0)
    out={}
    for j,(a,b) in enumerate(PAIRS):
        v=raw[:,j]
        out[a+'-'+b]=dict(n=len(v),sources=len(counts),fixed=int(sum(v==1)),broken=int(sum(v==-1)),
                          pp=float(v.sum()*100/len(v)),ci=bounds[:,j].tolist())
    return out


def audit(build=False):
    result={}
    s=load(PUBLIC/'summary.json')
    for m in SIZES:
        train=load(PUBLIC/(m+'_training.json'))
        seen={q['stem'] for k in ('fit','dev') for r in train[k] for q in r['items']}
        rows=lines(PUBLIC/(m+'.jsonl'))
        result[m]={}
        for g in ('all','fresh','repeat'):
            d=compare(rows,seen,g)
            for k in ('kept','mass'):
                r=d['fusion-'+k]
                check(r['fixed']==s[m][g]['fixed'][k] and r['broken']==s[m][g]['broken'][k]
                      and r['ci']==s[m][g]['delta'][k]['ci'],'Contrast drift')
            result[m][g]=d
    p=PUBLIC/'contrasts.json'
    if build and not p.exists():
        dump(p,result)
    check(load(p)==result,'Changed paired effects')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--build',action='store_true')
    for m,x in audit(p.parse_args().build).items():
        for g,t in x.items():
            print(m,g,'stats vs drop',t['stats-drop'],'mass vs kept',t['mass-kept'])
