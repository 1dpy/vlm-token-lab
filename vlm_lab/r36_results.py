"""Recompute the locked spatial test with no images, weights or GPU."""
import argparse
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from .r27_data import dump
from .r35_dev import validate
from .r36_data import PUBLIC, PRIMARY, UNARY, N, SIZES, check, load, prior, timed_indices
from .r36_dev import design, accuracy, routes, fingerprint

TIMED = ('full','r34','axis')
METHODS = (*TIMED,'roles')
COHORTS = {'relations':PRIMARY, 'horizontal':(6,7), 'vertical':(0,1),
           'position':UNARY, 'directions':PRIMARY+UNARY, 'control':(8,9)}
DRAWS = 10000


def order(i,t):
    seq = TIMED if i%2==0 else TIMED[::-1]
    j = (i+t)%3
    return seq[j:]+seq[:j]


def isolation(data):
    rows,screen = data['rows'],data['screen']
    check(len(rows)==N==528 and screen['old']==2808 and screen['stems']==37379
          and screen['minimum']>3,'Cohort')
    check(Counter((x['group'],x['y']) for x in rows)==
          {(i,j):n for i,n in enumerate(SIZES) for j in range(2)},'Strata drift')
    prev = load(prior.PUBLIC/'dev.json')
    for name in ('selective/dev_inputs','selective/confirm_inputs','latency/inputs','retention/inputs'):
        for r in load(Path('examples')/(name+'.json'))['rows']:
            prev.extend(dict(x,stem=r['stem']) for x in r['sources'])
    for k in ('source','sha','qid','stem'):
        fresh = {x[k] for x in rows}
        check(len(fresh)==N and not fresh.intersection(x[k] for x in prev),'Leakage '+k)
    return rows


def seal():
    check(load(PUBLIC/'design.json')==design(),'Changed method')
    dev = load(PUBLIC/'dev.json')
    check(accuracy(dev['records'])==dev['score'],'Changed dev scores')
    rows = isolation(load(PUBLIC/'inputs.json'))
    spans = load(PUBLIC/'spans.json')
    check(len(spans)==len(rows),'Missing spans')
    for s,x in zip(spans,rows,strict=True):
        allowed = (1,2) if x['group'] in PRIMARY else (1,) if x['group'] in UNARY else (0,)
        check(s in allowed,'Unexpected span count')
    paths = [PUBLIC/(k+'.json') for k in ('inputs','dev','design','spans')]
    paths += [Path(__file__).with_name('r36_'+k+'.py') for k in ('study','results')]
    return dict(files={p.name:fingerprint(p) for p in paths},timed=timed_indices(rows),
                order=[list(order(i,t)) for i in range(48) for t in range(3)],
                draws=DRAWS,accuracy_seed=3601,timing_seed=3602)


def resample(strata,seed):
    rng = np.random.default_rng(seed)
    bins = sorted(set(strata))
    rows = []
    for g in bins:
        candidates = np.array([i for i,x in enumerate(strata) if x==g])
        rows.append(rng.choice(candidates,size=(DRAWS,len(candidates))))
    return np.concatenate(rows,axis=1)


def exact(fixed,broken):
    n = fixed+broken
    return min(1.,2*sum(comb(n,i) for i in range(min(fixed,broken)+1))/(2**n))


def compare(a,b,draws):
    d = a.astype(int)-b.astype(int)
    fixed,broken = int((d>0).sum()),int((d<0).sum())
    samples = 100*d[draws].mean(1)
    return dict(fixed=fixed,broken=broken,pp=float(100*d.mean()),
                ci=np.percentile(samples,[2.5,97.5]).tolist(),p=exact(fixed,broken))


def scores(rows,values):
    y = np.array([x['y'] for x in rows])
    p = {m:np.array([r['scores'][m]['z'][1]>r['scores'][m]['z'][0] for r in values]) for m in METHODS}
    ok = {m:v==y for m,v in p.items()}
    draws = resample([(r['group'],r['y']) for r in rows],3601)
    stats = {k:dict(hits=int(a.sum()),positive=int(a[y==1].sum()),negative=int(a[y==0].sum()))
             for k,a in ok.items()}
    delta = {a+'-'+b:compare(ok[a],ok[b],draws) for a,b in
             [('axis','r34'),('axis','roles'),('roles','r34'),('axis','full'),('r34','full')]}
    outcomes = []
    for f,b in [(1,1),(1,0),(0,1),(0,0)]:
        mask = (ok['full']==f)&(ok['r34']==b)
        outcomes.append(dict(full=f,r34=b,n=int(mask.sum()),correct=int(ok['axis'][mask].sum())))
    change = {}
    for m in ('roles','r34'):
        swaps = [len(set(v['scores'][m]['idx'])-set(v['scores']['axis']['idx'])) for v in values]
        change[m]=dict(mean=float(np.mean(swaps)),changed=int(np.count_nonzero(swaps)))
    return dict(n=len(y),stats=stats,delta=delta,outcomes=outcomes,changes=change)


def timing(rows,values,tag):
    check(len(rows)==len(values)==48,'Timing size')
    for x,r in zip(rows,values,strict=True):
        check(r['sha']==x['sha'] and r['tag']==tag and r['checked']==9,'Timing match')
    raw = np.array([[r['ms'][k] for k in TIMED] for r in values])
    check(raw.shape==(48,3,3) and np.isfinite(raw).all() and raw.min()>0,'Timing values')
    med = np.median(raw,axis=2)
    sample = resample([(r['group'],r['y']) for r in rows],3602)
    diff = {}
    for i,j in [(1,0),(2,0),(2,1)]:
        pct = 100*(1-med[:,i]/med[:,j])
        ci = np.percentile(np.median(pct[sample],axis=1),[2.5,97.5])
        diff[TIMED[i]+'-'+TIMED[j]] = dict(pct=float(np.median(pct)),ci=ci.tolist(),wins=int((pct>0).sum()))
    return dict(ms=dict(zip(TIMED,np.median(med,axis=0).tolist())),
                p90=dict(zip(TIMED,np.percentile(med,90,axis=0).tolist())),
                delta=diff,calls=int(raw.size))


def gates(results,speed):
    rel = results['relations']
    d = rel['delta']['axis-r34']
    a,b,f = (rel['stats'][k]['hits'] for k in ('axis','r34','full'))
    u = results['position']['delta']['axis-r34']
    v = speed['delta']['axis-full']
    return dict(gain=d['pp']>=2,confidence=d['ci'][0]>0,gap=max(0,f-a)<max(0,f-b),
                ablation=rel['delta']['axis-roles']['pp']>0,position=u['broken']-u['fixed']<=2,
                overall=results['directions']['delta']['axis-r34']['pp']>0,
                speed=v['pct']>=20 and v['ci'][0]>0,overhead=speed['delta']['axis-r34']['pct']>=-3)


def validate_image(x,r,tag,span_count):
    check(r['sha']==x['sha'] and r['tag']==tag and r['fallbacks']==0,'Identity or fallback')
    outputs = r['scores']
    check(set(outputs)==set(METHODS),'Missing output')
    for k,v in outputs.items():
        validate(v)
        check(('idx' in v)==(k!='full'),'Wrong branch')
    fixed = r['anchors']
    check(len(fixed)==16 and len({(a//64,a%16//4) for a in fixed})==16
          and set(fixed)<=set(outputs['r34']['idx']),'Anchors')
    if x['group'] in COHORTS['control']:
        check(outputs['axis']==outputs['roles']==outputs['r34'],'Unrelated prediction changed')
    else:
        routes(outputs['axis'],outputs['roles'],fixed)
        expected = 'x' if x['group'] in (2,3,6,7) else 'y'
        check(outputs['axis']['axis']==expected,'Axis mismatch')
        check(outputs['axis']['roles']==span_count,'Content spans changed')


def verify(build=False):
    plan = load(PUBLIC/'plan.json')
    check(plan==seal(),'Changed plan')
    tag = fingerprint(PUBLIC/'plan.json')
    rows = load(PUBLIC/'inputs.json')['rows']
    values = load(PUBLIC/'confirm.json')
    for x,r,s in zip(rows,values,load(PUBLIC/'spans.json'),strict=True):
        validate_image(x,r,tag,s)
    metrics = {}
    for k,groups in COHORTS.items():
        ids = [i for i,x in enumerate(rows) if x['group'] in groups]
        metrics[k] = scores([rows[i] for i in ids],[values[i] for i in ids])
    times = timing([rows[i] for i in plan['timed']],load(PUBLIC/'times.json'),tag)
    res = load(PUBLIC/'resources.json')
    env = load(Path('examples/latency/plan.json'))
    check(res['tag']==tag and res['fallbacks']==0 and
          all(res[k]==env[k] for k in ('torch','transformers','gpu','bnb')), 'Environment')
    check(set(res['build'])=={'vision','early','dense','compact','guard','roles1','axis1','roles2','axis2'},
          'Missing graphs')
    checks = gates(metrics,times)
    adoption = all(checks.values())
    single = sum(r['scores']['axis']['roles']==1 for x,r in zip(rows,values,strict=True)
                 if x['group'] in PRIMARY)
    result = dict(groups=metrics,speed=times,gates=checks,adopt=adoption,single_span_relations=single,
                  standalone=adoption and metrics['relations']['delta']['axis-roles']['ci'][0]>0)
    path = PUBLIC/'summary.json'
    if build and not path.exists():
        dump(path,result)
    check(load(path)==result,'Changed results')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    value=verify(parser.parse_args().build)
    for k,r in value['groups'].items():
        print(k,r['n'],[r['stats'][m]['hits'] for m in METHODS],r['delta']['axis-r34'])
    print('Ablation',value['groups']['relations']['delta']['axis-roles'])
    print('Timing',value['speed'])
    print('Decision',value['gates'],value['adopt'],value['standalone'])
