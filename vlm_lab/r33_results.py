"""R33 paired numerical replay. No media, trained weights or GPU required."""
import argparse
from pathlib import Path
import numpy as np
from .r27_results import check,load,dump,fingerprint

PUBLIC=Path('examples/selective')
ARMS=('uniform','drop','mean','selective')
TIMED=('full',*ARMS)
METHODS=('smol','gray',*TIMED)


def paired(a,b,draw):
    def effect(v):
        means=v[draw].mean(1)
        return dict(pp=float(v.mean()*100),ci=(np.percentile(means,[2.5,97.5])*100).tolist())
    return dict(fixed=int((a&~b).sum()),broken=int((~a&b).sum()),
                single=effect(a.mean(1)-b.mean(1)),pair=effect(a.all(1).astype(float)-b.all(1)))


def report(y,p):
    check(y.ndim==2 and y.shape[1]==2 and np.all(y.sum(1)==1),'Non-opposite pair')
    check(all(x.shape==y.shape for x in p.values()),'Answer size')
    draw=np.random.default_rng(3301).integers(len(y),size=(10000,len(y)))
    result={}
    correct={}
    for k,x in p.items():
        ok=x==y
        correct[k]=ok
        both=ok.all(1)
        wrong=(~ok).all(1)
        result[k]=dict(hits=int(ok.sum()),both=int(both.sum()),opposite=int(wrong.sum()),
                       same=int((x[:,0]==x[:,1]).sum()),yes=int(x.sum()),
                       positive=int(ok[y==1].sum()),negative=int(ok[y==0].sum()),
                       ci=(np.percentile(ok.mean(1)[draw].mean(1),[2.5,97.5])*100).tolist())
    comparisons=[('full','gray'),('full','smol'),('drop','uniform'),('drop','full'),
                 ('selective','drop'),('selective','mean'),('selective','uniform'),('selective','full')]
    changes={a+'-'+b:paired(correct[a],correct[b],draw) for a,b in comparisons if a in p and b in p}
    return dict(pairs=len(y),stats=result,delta=changes)


def get(phase,name):
    return load(PUBLIC/(phase+'_'+name+'.json'))


def check_item(item):
    for m in ARMS:
        idx=item[m]['idx']
        check(len(idx)==len(set(idx))==32 and sorted(idx)==idx and 0<=idx[0] and idx[-1]<256,'Wrong positions')
        if m!='uniform':
            check(idx==item['drop']['idx'] and len({(s//64,s%16//4) for s in idx})==16,'Selection mismatch')
        a,b=item[m]['counts']
        check(0<=b<=min(32,a) and a<=224,'Merge size')
        if m=='mean':
            check(a==224,'Mean control')
        elif m!='selective':
            check(a==0,'Unexpected merge')


def unpack(phase):
    prefix=lambda n:PUBLIC/(phase+'_'+n+'.json')
    base=get(phase,'base')
    meta=get(phase,'plan')
    check(meta['base']==fingerprint(prefix('base')) and meta['gate']==fingerprint(PUBLIC/'gate.json'),'Base drift')
    check(base['inputs']==fingerprint(prefix('inputs')) and base['policy']==fingerprint(Path('docs/33-protocol.md')),'Inputs')
    for k,h in (base['code']|meta['code']).items():
        check(fingerprint(Path(__file__).with_name(k+'.py'))==h,'Source drift '+k)
    for m in ('smol','qwen'):
        check(meta[m]==fingerprint(prefix(m)),'Results drift')
    rows=get(phase,'inputs')['rows']
    check(len(rows)==(32 if phase=='dev' else 192),'Size changed')
    groups=[]
    scores={k:[] for k in METHODS}
    labels=[]
    totals=[]
    for i,(r,s,q,c) in enumerate(zip(rows,get(phase,'smol'),get(phase,'qwen'),get(phase,'compressed'),strict=True)):
        check(s['tag']==q['tag']==meta['base'] and c['tag']==fingerprint(prefix('plan')),'Different run')
        if i<2:
            check(q.get('native'),'No native parity')
        labels.append([im['y'] for im in r['sources']])
        groups.append(r['group'])
        scores['smol'].append(s['smol'])
        scores['full'].append(q['full'])
        scores['gray'].append([q['gray']]*2)
        for item in c['items']:
            check_item(item)
            totals.append(item['selective']['counts'])
        for m in ARMS:
            scores[m].append([u[m]['z'] for u in c['items']])
    values={k:np.asarray(z) for k,z in scores.items()}
    check(all(z.shape==(len(rows),2,2) and np.isfinite(z).all() for z in values.values()),'Invalid logits')
    check(set(groups)=={0,1,2} and all(sorted(y)==[0,1] for y in labels),'Wrong group')
    check(any(v[0]!=v[1] for v in scores['full']),'No image response')
    return np.array(labels),np.array(groups),{k:z.argmax(2) for k,z in values.items()},totals


def speed():
    r=load(PUBLIC/'times.json')
    rows=get('confirm','inputs')['rows']
    check(len(r)==24 and [v['sha'] for v in r]==[a['sha'] for row in rows[:12] for a in row['sources']],'Timing inputs')
    tag=fingerprint(PUBLIC/'confirm_plan.json')
    check(all(x['tag']==tag for x in r),'Timing revision')
    a=np.array([[v['ms'][k] for k in TIMED] for v in r])
    check(a.shape==(24,5,3) and np.isfinite(a).all() and a.min()>0,'Timing values')
    t=np.median(a,axis=2)
    ratio=t[:,-1]/t[:,2]-1
    ids=np.random.default_rng(3302).integers(12,size=(10000,12))
    dist=np.median(ratio.reshape(12,2)[ids].reshape(len(ids),-1),axis=1)
    return dict(ms=dict(zip(TIMED,np.median(t,axis=0).tolist())),calls=int(a.size),
                relative=float(np.median(ratio)*100),ci=(100*np.percentile(dist,[2.5,97.5])).tolist())


def video():
    root=Path('examples/correctness')
    old=load(root/'diagnostic.json')
    new=load(PUBLIC/'video_audit.json')
    check(new['original']==fingerprint(root/'diagnostic.json'),'Different diagnostic')
    labels=np.array(load(root/'training.json')['labels'])
    parts=[]
    for a,b in zip(old['records'],new['records'],strict=True):
        check(a['source']==b['source'] and a['sha']==b['sha'] and len(a['scores'])==len(b['scores']),'Different dev')
        parts.append(np.array([a['scores'],b['scores']]).argmax(-1))
    allp=np.hstack(parts)
    check(allp.shape==(2,265) and len(parts)==64,'R29 cohort')
    x,y=allp==labels
    d=np.array([(a.shape[1]) for a in parts])
    diff=np.add.reduceat(y.astype(int)-x.astype(int),np.r_[0,d.cumsum()[:-1]])
    idx=np.random.default_rng(3303).integers(64,size=(10000,64))
    return dict(old=int(x.sum()),new=int(y.sum()),fixed=int((~x&y).sum()),broken=int((x&~y).sum()),
                ci=(100*np.percentile(diff[idx].sum(1)/d[idx].sum(1),[2.5,97.5])).tolist())


def adopt(a,t):
    s=a['stats']
    u=s['selective']
    delta=a['delta']['selective-drop']['single']
    return bool(delta['pp']>=2 and delta['ci'][0]>0 and all(u[k]>=s['drop'][k] for k in
                ('both','positive','negative')) and u['hits']>max(s[m]['hits'] for m in ('uniform','mean'))
                and t['relative']<=10)


def verify(build=False):
    initial=load(PUBLIC/'mask_audit.json')
    check(len(initial['dev_qwen'])==32 and all(r['full'][0]==r['full'][1]==r['gray']
          for r in initial['dev_qwen']),'Unexpected invalid pass')
    result={}
    entries=[]
    for phase in ('dev','confirm'):
        inputs=get(phase,'inputs')
        entries.extend(inputs['rows'])
        check(inputs['screen']['minimum']>3 and inputs['screen']['old']==1784,'Bad screen')
        y,g,p,c=unpack(phase)
        r=report(y,p)
        if phase=='dev':
            gate=load(PUBLIC/'gate.json')
            check(gate['hits']==r['stats']['full']['hits'] and gate['both']==r['stats']['full']['both']
                  and gate['advance'] and gate['hits']>=.6*y.size and gate['both']>=.3*len(y),'Development gate')
        else:
            result['groups']={name:report(y[g==i],{k:v[g==i] for k,v in p.items()})
                              for i,name in enumerate(['attr','obj','rel'])}
        r['mean_sources'],r['mean_receivers']=np.mean(c,axis=0).tolist()
        result[phase]=r
    check(len({r['stem'] for r in entries})==224,'Repeated question')
    for k in ('source','qid','sha'):
        check(len({im[k] for r in entries for im in r['sources']})==448,'Repeated '+k)
    result.update(speed=speed(),video=video(),layer_positions=[256*36,256*4+32*32])
    result['adopt']=adopt(result['confirm'],result['speed'])
    f=PUBLIC/'summary.json'
    if build and not f.exists():
        dump(f,result)
    check(load(f)==result,'Changed summary')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    s=verify(parser.parse_args().build)
    for p in ('dev','confirm'):
        print(p,{k:(x['hits'],x['both']) for k,x in s[p]['stats'].items()})
    print('Fusion vs drop',s['confirm']['delta']['selective-drop'])
    print('Speed',s['speed'],'video diagnostic',s['video'],'adopt',s['adopt'])
