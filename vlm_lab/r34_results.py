"""R34: audit input and code identity, paired answers, timing and adoption on CPU."""
import argparse
from pathlib import Path
import numpy as np
from .r27_results import load,dump,check,fingerprint
from .r33_results import get,report

PUBLIC=Path('examples/latency')
OLD=Path('examples/selective')
METHODS=('full','short','fast_full','fast_short')


def order(i,t):
    # Balance the four measurement positions and adjacent paths across images.
    offset=(i+2*t)%4
    ring=METHODS if (i//4+t)%2==0 else METHODS[::-1]
    return ring[offset:]+ring[:offset]


def seal():
    d=load(PUBLIC/'dev.json')
    check(d['advance'],'Failed developer gate')
    files=['r34_dev','r34_results','r34_study','r34_data','r34_profile','qwen_replay',
           'r33_base','r33_data','qwen_chat','llava','selective_evidence']
    inputs=['dev','profile','inputs']
    old=['dev_qwen','dev_compressed','confirm_qwen','confirm_compressed','confirm_inputs','dev_inputs','confirm_base']
    return dict(policy=fingerprint(Path('docs/34-protocol.md')),
                code={k:fingerprint(Path(__file__).with_name(k+'.py')) for k in files},
                records={k:fingerprint(PUBLIC/(k+'.json')) for k in inputs},
                history={k:fingerprint(OLD/(k+'.json')) for k in old},
                order=[list(METHODS.index(m) for m in order(i,t)) for i in range(48) for t in range(3)])


def pair_saving(fast,base):
    a,b=np.asarray(fast,dtype=float),np.asarray(base,dtype=float)
    check(a.shape==b.shape and a.ndim==1 and a.size>0 and a.size%2==0,'Incomplete timing pairs')
    check(np.isfinite(a).all() and np.isfinite(b).all() and min(a.min(),b.min())>0,'Invalid timing')
    savings=100*(1-a/b)
    ids=np.random.default_rng(3401).integers(len(a)//2,size=(10000,len(a)//2))
    dist=np.median(savings.reshape(-1,2)[ids].reshape(10000,-1),axis=1)
    return dict(pct=float(np.median(savings)),ci=np.percentile(dist,[2.5,97.5]).tolist(),wins=int((a<b).sum()))


def timing(rows):
    ms=np.array([[v['ms'][k] for k in METHODS] for v in rows])
    check(ms.shape==(48,4,3) and np.isfinite(ms).all() and ms.min()>0,'Timing rows')
    a=np.median(ms,axis=2)
    contrasts=[(1,0),(3,2),(2,0),(3,1)]
    return dict(calls=int(ms.size),ms={k:float(np.median(a[:,i])) for i,k in enumerate(METHODS)},
                p90={k:float(np.percentile(a[:,i],90)) for i,k in enumerate(METHODS)},
                delta={METHODS[x]+'-'+METHODS[y]:pair_saving(a[:,x],a[:,y]) for x,y in contrasts})


def decision(delta,matched,regression):
    return bool(delta['pct']>=5 and delta['ci'][0]>0 and matched and regression)


def agree(a,b):
    def pick(v):
        check(len(v['z'])==2 and np.isfinite(v['z']).all(),'Bad scores')
        return v['z'][1]>v['z'][0]
    return (pick(a)==pick(b) and all(a.get(k)==b.get(k) for k in ('idx','counts')))


def cohort(rows,records,tag,prior=False):
    b=get('confirm','qwen')
    c=get('confirm','compressed')
    exact=[0,0]
    matched=[0,0]
    prediction={k:[] for k in METHODS}
    fallback=0
    for i,(row,r) in enumerate(zip(rows,records,strict=True)):
        check(r['tag']==tag and len(r['items'])==2,'Plan drift')
        for j,(source,item) in enumerate(zip(row['sources'],r['items'],strict=True)):
            check(item['sha']==source['sha'],'Order drift')
            fallback+=item['fallbacks']
            pred=item['results'].copy()
            if prior:
                pred.update(full=dict(z=b[i]['full'][j]),short=c[i]['items'][j]['selective'])
            for k in METHODS:
                a=pred[k]
                if k.endswith('short'):
                    idx=a['idx']
                    check(len(idx)==32 and sorted(set(idx))==idx and 0<=idx[0]<=idx[-1]<256,'Budget')
                    send,receive=a['counts']
                    check(0<=receive<=min(send,32) and send<=224,'Counts')
                prediction[k].append(int(a['z'][1]>a['z'][0]))
            for n,k in enumerate(('full','short')):
                exact[n]+=int(pred[k]==pred['fast_'+k])
                matched[n]+=int(agree(pred[k],pred['fast_'+k]))
    return dict(exact=exact,matched=matched,n=2*len(rows),fallbacks=fallback),{
           k:np.array(v).reshape(-1,2) for k,v in prediction.items()}


def verify(build=False):
    read=lambda k:load(PUBLIC/(k+'.json'))
    plan=read('plan')
    check(all(plan[k]==v for k,v in seal().items()),'Source or plan drift')
    tag=fingerprint(PUBLIC/'plan.json')
    new=read('inputs')
    rows=new['rows']
    legacy=get('confirm','inputs')['rows']
    total=rows+legacy+get('dev','inputs')['rows']
    check(len(rows)==96 and len(legacy)==192 and len({v['stem'] for v in total})==320,'Sample sizes')
    for k in ('source','sha','qid'):
        check(len({x[k] for r in total for x in r['sources']})==640,'Repeated '+k)
    check(new['screen']['old']==2232 and new['screen']['minimum']>3,'Screen')
    y=np.array([[x['y'] for x in r['sources']] for r in rows])
    fresh,p=cohort(rows,read('confirm'),tag)
    reg,_=cohort(legacy,read('regression'),tag,prior=True)
    scores=report(y,dict(full=p['fast_full'],drop=p['fast_short']))
    original=report(y,dict(full=p['full'],drop=p['short']))
    times=read('times')
    check([v['sha'] for v in times]==[x['sha'] for r in rows[:24] for x in r['sources']]
          and all(t['tag']==tag for t in times),'Timing order')
    speed=timing(times)
    profile=read('profile')
    check(len(profile)==12,'Profile size')
    for i,r in enumerate(profile):
        check(r['full']['z']==get('dev','qwen')[i]['full'][0] and
              r['selective']['z']==get('dev','compressed')[i]['items'][0]['selective']['z'],'Profile output')
    profile={k:{n:float(np.median([r[k][n] for r in profile])) for n in profile[0][k] if n!='z'}
             for k in ('full','selective')}
    dev=read('dev')
    check(len(dev['rows'])==64 and all(x['match'] for r in dev['rows'] for x in r.values()),'Development')
    savings=100*float(np.median([1-r['short']['ms']/r['full']['ms'] for r in dev['rows']]))
    check(savings>=5,'Developer savings')
    res=read('resources')
    check(res['tag']==tag and set(res['build'])=={'vision','dense','compact','early'},'Build log')
    adopt=decision(speed['delta']['fast_short-fast_full'],fresh['matched']==[192,192],reg['matched']==[384,384])
    result=dict(dev_saved=savings,profile=profile,speed=speed,original=original,scores=scores,
                groups=[sum(r['group']==i for r in rows) for i in range(3)],fresh=fresh,regression=reg,
                build=res['build'],peak=res['peak'],reserved=res['reserved'],adopt=adopt)
    if build and not (PUBLIC/'summary.json').exists():
        dump(PUBLIC/'summary.json',result)
    check(read('summary')==result,'Changed summary')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    result=verify(parser.parse_args().build)
    for k in ('fresh','regression','scores','speed','build','peak','adopt'):
        print(k,result[k])
