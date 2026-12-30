"""One source, one vote. Never pool repeated answer orders as new observations."""
import numpy as np
from .r31_data import check

METHODS=('full','drop','retain','correct','flow','dense','kept','plain','fused')
TIMED=('full','drop','retain','correct','dense','kept','fused')


def outcomes(entries,observations):
    y=np.array([z['labels'] for z in entries])
    o=np.array([z['order'] for z in entries])
    check(np.all(np.sort(y,axis=1)==[0,1,2]) and np.all(np.sort(o,axis=1)==[0,1,2]),'Balance')
    pred={}
    for k in METHODS:
        z=np.array([[[a['scores'][k] for a in clip] for clip in r['clips']] for r in observations])
        check(z.shape[:2]==y.shape and z.shape[2] in (1,3) and z.shape[3]==3 and np.isfinite(z).all(),'Scores')
        ids=(z.argmax(-1)+np.arange(z.shape[2]))%3
        pred[k]=o[np.arange(len(o))[:,None,None],ids]
    return y,pred


def gate(entries,rows):
    y,p=outcomes(entries,rows)
    hits={k:int((x[...,0]==y).sum()) for k,x in p.items()}
    groups={k:int((x[...,0]==y).all(1).sum()) for k,x in p.items()}
    ok=all(groups['fused']>=groups[k]+2 and hits['fused']>=hits[k] for k in ('retain','correct'))
    return dict(hits=hits,triples=groups,advance=ok)


def draw(categories):
    cats=np.array(categories)
    rng=np.random.default_rng(3101)
    return np.concatenate([rng.choice(np.flatnonzero(cats==k),size=(10000,int((cats==k).sum())))
                           for k in np.unique(cats)],axis=1)


def interval(x):
    return np.percentile(x,[2.5,97.5]).round(5).tolist()


def rate(values,ix):
    return dict(pct=round(float(values.mean()*100),5),ci=interval(values[ix].mean(1)*100))


def summarize(entries,rows):
    n=len(entries)
    y,p=outcomes(entries,rows)
    ix=draw([e['group'] for e in entries])
    stats={}
    raw={}
    for k,x in p.items():
        a=x[...,0]
        good=(a==y)
        h=good.sum(1)
        raw[k]=dict(acc=h/3,triple=(h==3).astype(int),pair=(good|(y==2)).all(1).astype(int))
        orders=(x==y[...,None]).all(1)
        gray=sum(int(np.argmax(r['gray'][k])==d['order'].index(v)) for r,d in zip(rows,entries) for v in d['labels'])
        stats[k]=dict(hits=int(h.sum()),triples=int((h==3).sum()),pairs=int(raw[k]['pair'].sum()),gray=gray,
                      matrix=np.bincount((y*3+a).ravel(),minlength=9).reshape(3,3).tolist(),
                      orders=orders.sum(0).tolist(),robust=int(orders.all(1).sum()),
                      stable=int((x==x[:,:,[0]]).all(2).sum()),fixed=int((a==a[:,:1]).all(1).sum()),
                      **{m:rate(v,ix) for m,v in raw[k].items()})
    delta={}
    for k,z in raw.items():
        if k=='fused':
            continue
        d={m:rate(raw['fused'][m]-v,ix) for m,v in z.items()}
        gain=raw['fused']['triple']-z['triple']
        d.update(gain=int((gain>0).sum()),loss=int((gain<0).sum()))
        delta[k]=d
    # Chance expectation under all six within-source permutations, including identity.
    from itertools import permutations
    shuffled=[(p['fused'][:,list(order),0]==y) for order in permutations(range(3))]
    shuffle=np.array(shuffled)
    mismatch=dict(acc=round(float(100*shuffle.mean()),5),triple=round(float(100*shuffle.all(-1).mean()),5))
    return dict(n=n,stats=stats,delta=delta,permutation=mismatch)


def timed_ids(entries):
    return sorted(i for g in range(3) for i in [j for j,r in enumerate(entries) if r['group']==g][:4])


def summarize_time(entries,times):
    ids=timed_ids(entries)
    check([v['index'] for v in times]==ids,'Wrong timing sources')
    ix=draw([entries[i]['group'] for i in ids])
    values=np.array([[[[turn[m] for m in TIMED] for turn in clip] for clip in r['ms']] for r in times])
    check(values.shape==(12,3,3,len(TIMED)) and np.isfinite(values).all() and values.min()>0,'Bad times')
    costs=np.median(values,axis=2).mean(1)
    def result(xs):
        return dict(median=round(float(np.median(xs)),5),ci=interval(np.median(xs[ix],1)))
    return {k:dict(ms=result(costs[:,i]),**{b:result(100*(costs[:,i]/costs[:,TIMED.index(b)]-1))
                   for b in ('retain','full')}) for i,k in enumerate(TIMED)}


def compute(entries,rows,times):
    out={}
    for t,groups in [('all',(0,1,2)),('person',(0,)),('items',(1,2)),('familiar',(1,)),('novel',(2,))]:
        ids=[i for i,v in enumerate(entries) if v['group'] in groups]
        out[t]=summarize([entries[i] for i in ids],[rows[i] for i in ids])
    delta=out['all']['delta']
    def effect(k,threshold):
        return delta[k]['triple']['pct']>=threshold and delta[k]['triple']['ci'][0]>0
    speed=summarize_time(entries,times)
    passed=all(effect(k,10) and delta[k]['acc']['pct']>=0 for k in ('retain','correct'))
    out.update(speed=speed,calls=len(TIMED)*108,adopt=passed and speed['fused']['retain']['median']<=10,
               fusion=effect('kept',5),ranking=effect('plain',5))
    return out
