"""Recompute R35 selection, paired effects, budget and timing from public records."""
import argparse
from pathlib import Path
import numpy as np

from .r27_results import check, load, dump, fingerprint
from .r33_results import paired
from .r34_results import pair_saving
from .r35_dev import PUBLIC, decide, validate, overlap, specification

STUDY = PUBLIC/'r35'
TIMED = ('full', 'r34', 'candidate')
METHODS = (*TIMED, 'drop')
GROUPS = ('attribute', 'object', 'relation')


def order(i, t):
    a = TIMED if i%2==0 else TIMED[::-1]
    d = (i+t)%3
    return a[d:]+a[:d]


def isolation(fresh, dev):
    rows = fresh['rows']
    prior = [r for f in ('selective/dev_inputs','selective/confirm_inputs','latency/inputs')
             for r in load(Path('examples')/(f+'.json'))['rows']]
    audit = fresh['screen']
    check(len(rows)==192 and audit['old']==2424 and audit['stems']==32909 and audit['minimum']>3, 'Screen')
    check(len({r['stem'] for r in rows+prior})==len(rows)+len(prior), 'Stem reuse')
    check(not {r['stem'] for r in rows}.intersection(d['stem'] for d in dev), 'Dev stem overlap')
    for k in ('source','qid','sha'):
        keys = {x[k] for r in rows for x in r['sources']}
        old = {x[k] for r in prior for x in r['sources']} | {d[k] for d in dev}
        check(len(keys)==384 and keys.isdisjoint(old), 'Repeated '+k)
    check(all(sorted(x['y'] for x in r['sources'])==[0,1] for r in rows), 'Opposite labels')
    check(set(r['group'] for r in rows)=={0,1,2}, 'Group labels')


def seal():
    design = PUBLIC/'design.json'
    check(load(design)==specification(), 'Implementation drift')
    dev = load(PUBLIC/'dev.json')
    check(all(d['tag']==fingerprint(design) for d in dev), 'Development drift')
    choice = decide(dev)
    check(choice==load(PUBLIC/'selection.json'), 'Selection drift')
    isolation(load(PUBLIC/'inputs.json'),dev)
    paths = [PUBLIC/(k+'.json') for k in ('design','dev','selection','inputs')]
    paths += [Path(__file__).with_name(k+'.py') for k in
              ('r35_study','r35_results','r33_results','r34_results')]
    return dict(method=choice['method'], files={p.name:fingerprint(p) for p in paths},
                order=[list(order(i,t)) for i in range(48) for t in range(3)],
                accuracy_seed=3501, timing_seed=3401, draws=10000)


def predictions(rows, items, tag):
    sources = [x for r in rows for x in r['sources']]
    out = {k:[] for k in METHODS}
    replaces = []
    for x,d in zip(sources,items,strict=True):
        check(d['sha']==x['sha'] and d['tag']==tag and d['fallbacks']==0, 'Order or run drift')
        r = d['scores']
        check(set(r)==set(METHODS), 'Missing arm')
        fixed = d['anchors']
        check(len(fixed)==16 and len({(j//64,j%16//4) for j in fixed})==16, 'Anchor layout')
        for k,a in r.items():
            validate(a)
            check(('idx' in a)==(k!='full'), 'Unexpected selection')
            if k!='full':
                check(set(fixed)<=set(a['idx']), 'Missing anchor')
            out[k].append(int(a['z'][1]>a['z'][0]))
        check(r['drop']['idx']==r['candidate']['idx'] and r['drop']['counts']==[0,0], 'Deletion control')
        replaces.append(overlap(r['r34'], r['candidate']))
    return {k:np.asarray(v).reshape(-1,2) for k,v in out.items()}, replaces


def effects(y,p):
    check(y.ndim==2 and y.shape[1]==2 and np.all(y.sum(1)==1), 'Unpaired answers')
    draw = np.random.default_rng(3501).integers(len(y),size=(10000,len(y)))
    stats, good = {}, {}
    for k,a in p.items():
        check(a.shape==y.shape and np.isin(a,[0,1]).all(), 'Predictions')
        ok = good[k] = a==y
        stats[k] = dict(hits=int(ok.sum()), pairs=int(ok.all(1).sum()), wrong_pairs=int((~ok).all(1).sum()),
                        positive=int(ok[y==1].sum()), negative=int(ok[y==0].sum()),
                        ci=(np.percentile(ok.mean(1)[draw].mean(1),[2.5,97.5])*100).tolist())
    vs = [('candidate','r34'),('candidate','full'),('r34','full'),('candidate','drop')]
    delta = {a+'-'+b:paired(good[a],good[b],draw) for a,b in vs}
    # Break down changes by full correctness and old compressed correctness.
    table = []
    for f,s in ((1,1),(1,0),(0,1),(0,0)):
        mask = (good['full']==f)&(good['r34']==s)
        table.append(dict(full=f, r34=s, count=int(mask.sum()), retained=int(good['candidate'][mask].sum())))
    return dict(n=int(y.size), stats=stats, delta=delta, outcomes=table)


def timing(times,items,tag):
    check(len(times)==48, 'Timing size')
    for row,d in zip(times,items[:48],strict=True):
        check(row['tag']==tag and row['sha']==d['sha'] and row['checked']==9, 'Timing drift')
    raw = np.array([[row['ms'][k] for k in TIMED] for row in times])
    check(raw.shape==(48,3,3) and np.isfinite(raw).all() and raw.min()>0, 'Bad times')
    t = np.median(raw,axis=2)
    return dict(calls=int(raw.size), ms=dict(zip(TIMED,np.median(t,axis=0).tolist())),
                p90=dict(zip(TIMED,np.percentile(t,90,axis=0).tolist())),
                delta={TIMED[i]+'-'+TIMED[j]:pair_saving(t[:,i],t[:,j]) for i,j in ((2,0),(2,1),(1,0))})


def gates(dev, results, speed):
    d = results['delta']['candidate-r34']['single']
    a,b,f = (results['stats'][k] for k in ('candidate','r34','full'))
    saving = speed['delta']['candidate-full']
    return dict(development=dev['improved'], gain=d['pp']>=1, confidence=d['ci'][0]>0,
                pairs=a['pairs']>=b['pairs'], gap=max(0,f['hits']-a['hits'])<max(0,f['hits']-b['hits']),
                acceleration=saving['pct']>=20 and saving['ci'][0]>0,
                overhead=speed['delta']['candidate-r34']['pct']>=-3)


def verify(build=False):
    plan = STUDY/'plan.json'
    check(load(plan)==seal(), 'Confirmation plan changed')
    tag = fingerprint(plan)
    rows = load(PUBLIC/'inputs.json')['rows']
    items = load(STUDY/'confirm.json')
    p, swaps = predictions(rows,items,tag)
    y = np.array([[x['y'] for x in r['sources']] for r in rows])
    group = np.array([r['group'] for r in rows])
    by_group = {}
    for j,k in enumerate(GROUPS):
        use = group==j
        by_group[k] = effects(y[use],{name:v[use] for name,v in p.items()})
    scores = effects(y,p)
    speed = timing(load(STUDY/'times.json'),items,tag)
    dev = load(PUBLIC/'selection.json')
    resources = load(STUDY/'resources.json')
    check(resources['tag']==tag and resources['fallbacks']==0, 'Wrong run')
    check(set(resources['build'])=={'vision','dense','early','compact',dev['method'],dev['method']+'_drop'},
          'Missing graph')
    check(all(resources[k]==load(Path('examples/latency/plan.json'))[k]
              for k in ('torch','gpu','transformers','bnb')), 'Environment changed')
    tests = gates(dev,scores,speed)
    result = dict(scores=scores, groups=by_group, speed=speed, gates=tests, adopt=all(tests.values()),
                  method=dev['method'], replacements=dict(mean=float(np.mean(swaps)), median=float(np.median(swaps)),
                    histogram=np.bincount(swaps,minlength=17).tolist()), positions=[9216,2048])
    path = STUDY/'summary.json'
    if build and not path.exists():
        dump(path,result)
    check(load(path)==result, 'Summary drift')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    r=verify(parser.parse_args().build)
    for name in ('scores','speed','replacements','gates','adopt'):
        print(name,r[name])
