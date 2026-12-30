"""Recompute R31 decisions from the released numerical observations. No models required."""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
from .r31_audit import LOCK,OUT,load,dump,check,fingerprint
from .r31_data import PUBLIC,PHASES,N
from .r31_stats import gate,compute,timed_ids,METHODS
from .r30_data import history
from .r30_results import stamp,lines
from .r31_study import scripts


def archive():
    for f in ('first','full_dev','training','dev_plan','confirm_plan','decision',
              'fit_inputs','dev_inputs','confirm_inputs'):
        dump(PUBLIC/(f+'.json'),load(OUT/(f+'.json')))
    for part in ('dev','confirm'):
        rows=[load(OUT/(part+'_scores')/f'{i}.json') for i in range(sum(N[part]))]
        (PUBLIC/(part+'.jsonl')).write_bytes(b''.join((json.dumps(r,allow_nan=False,sort_keys=True)+'\n').encode() for r in rows))
    ids=timed_ids(load(PUBLIC/'confirm_inputs.json')['rows'])
    dump(PUBLIC/'times.json',[load(OUT/'times'/f'{i}.json') for i in ids])
    dump(PUBLIC/'summary.json',replay())


def replay():
    def get(name):
        return load(PUBLIC/(name+'.json'))
    first,initial,fit=get('first'),get('full_dev'),get('training')
    check(first['program']==fingerprint(Path(__file__).with_name('r31_full.py'))
          and first['inputs']==stamp(get('dev_inputs')) and first['lock']==LOCK
          and first['protocol']==fingerprint(Path('docs/31-protocol.md')),'Full model lock')
    check(initial['plan']==stamp(first) and fit['full']==stamp(initial) and fit['fit']==stamp(get('fit_inputs'))
          and fit['sources']==[48,24] and fit['steps']==96,'Training lineage')
    ids=set()
    files,frames=history()
    stems={q[0] for v in load(Path('examples/correctness/plan.json'))['inputs'].values() for r in v for q in r[3]}
    for phase in ('dev','confirm'):
        for t in load(Path('examples/counterfactual')/(phase+'_inputs.json'))['rows']:
            stems.add(t['stem'])
            for _,h,f in t['sources']:
                files.add(h)
                frames.add(f)
            frames.add(t['second'])
    old=set()
    for phase in PHASES:
        inp=get(phase+'_inputs')
        data=inp['rows']
        check(Counter(z['group'] for z in data)==Counter({j:n for j,n in enumerate(N[phase]) if n})
              and min(inp['screen'].values())>25,'Source counts or near copies')
        current={r['stem'] for r in data}
        check(not current&stems,'Repeated stem')
        stems.update(current)
        for r in data:
            check(r['source'] not in ids and r['video'] not in files and len(set(r['frames'])-frames)==3,
                  'Source reuse')
            files.add(r['video'])
            frames.update(r['frames'])
            ids.add(r['source'])
            if phase!='confirm':
                old.add(r['target'])
            else:
                check((r['target'] not in old)==(r['group']==2),'Unseen objects')
            dx=np.array(r['delta'])
            check(np.all((np.abs(dx)>=.2)|(np.abs(dx)<=.025)) and sorted(r['labels'])==[0,1,2]
                  and sorted(r['order'])==[0,1,2] and np.where(abs(dx)<.1,2,(dx>0).astype(int)).tolist()==r['labels'],
                  'Geometry labels')
        if phase=='fit':
            continue
        plan=get(phase+'_plan')
        check(plan['code']==scripts() and plan['lock']==LOCK and plan['training']==stamp(fit)
              and plan['initial']==stamp(initial) and plan['data']==stamp(inp)
              and plan['env']==first['env'],'Locked environment or code drift')
        lock=stamp(plan)
        rows=lines(PUBLIC/(phase+'.jsonl'))
        for i,(d,t) in enumerate(zip(data,rows,strict=True)):
            check(t['index']==i and t['plan']==lock and t['source']==d['source']
                  and len(t['clips'])==3 and set(t['gray'])==set(METHODS),'Record mismatch')
            for c in t['clips']:
                check(len(c)==(1 if phase=='dev' else 3),'Rotations')
                for turn in c:
                    check(set(turn['scores'])==set(METHODS) and len(turn['grid'])==64,'Incomplete scores')
        if phase=='dev':
            dec=gate(data,rows)
            check(dec==get('decision') and dec['advance'],'Gate not passed')
            check(initial['scores']==[[c[0]['scores']['full'] for c in t['clips']] for t in rows]
                  and initial['hits']==dec['hits']['full'] and initial['triples']==dec['triples']['full'],'First pass')
            a=np.array([r['order'] for r in data])
            pred=np.take_along_axis(a,np.array(initial['scores']).argmax(-1),axis=1)
            y=np.array([r['labels'] for r in data])
            check(initial['matrix']==np.bincount((3*y+pred).flatten(),minlength=9).reshape(3,3).tolist(),'Initial matrix')
    check(len(ids)==162 and plan['decision']==stamp(dec),'Selection changed')
    times=get('times')
    check(all(t['plan']==lock for t in times),'Timing revision')
    return compute(data,rows,times)


def verify():
    s=replay()
    check(s==load(PUBLIC/'summary.json'),'Changed results')
    return s


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--build',action='store_true')
    if p.parse_args().build:
        archive()
    s=verify()
    print('R31: 162 sources, 72 confirmation triples,',s['calls'],'timed runs')
    for k in ('all','person','familiar','novel'):
        print(k,{m:(x['hits'],x['triples']) for m,x in s[k]['stats'].items()})
    print('Pass',s['adopt'],s['fusion'],s['ranking'])
