"""Post hoc video diagnosis only. Reuse R29 heads without refitting or promotion."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from .r32_results import PUBLIC,load,lines,dump,check

OLD=Path('examples/correctness/training.json')


def build():
    old=load(OLD)
    with np.load('runs/r29/private.npz',allow_pickle=False) as f:
        p=dict(f)
    h=sha256()
    for k in sorted(p):
        h.update(k.encode()+np.asarray(p[k],dtype='<f8').tobytes())
    check(h.hexdigest()==old['digest'],'R29 head')
    train=load(PUBLIC/'video_training.json')
    check(train['scores']['stats']==old['scores']['correct'],'Reference parity')
    records=[]
    for phase,rows in [('dev',train['dev']),('confirm',lines(PUBLIC/'video.jsonl'))]:
        logits=[]
        for i,r in enumerate(rows):
            with np.load(Path('runs/r32/video')/phase/(str(i)+'.npz'),allow_pickle=False) as a:
                check(str(a['sha'])==r['sha'],'Cache source')
                z=a['base'].astype(float)
                b=np.sort(z,axis=-1)
                scale=1/(1+b[:,2:3]-b[:,1:2])
                parts=[]
                predictions={}
                for k,m in [('context','context'),('kept','kept'),('omitted','correct')]:
                    y=a[k].astype(float)
                    parts.append((y-y.mean(1,keepdims=True))/p['s_'+k])
                    predictions[m]=(z+scale*(np.concatenate(parts,axis=2)@p['w_'+m])).tolist()
                logits.append(predictions)
                if phase=='confirm':
                    check(np.allclose(predictions['correct'],[q['z']['stats'] for q in r['items']],
                                      rtol=0,atol=1e-8),'Wrong statistics')
                    records.append(dict(source=r['source'],context=predictions['context'],prior=predictions['kept']))
        if phase=='dev':
            for k in ('context','kept','correct'):
                check(np.allclose(np.vstack([x[k] for x in logits]),old['scores'][k],rtol=0,atol=1e-8),'Dev parity')
    path=PUBLIC/'diagnostic.json'
    obj=dict(digest=old['digest'],records=records)
    if path.exists():
        check(load(path)==obj,'Changed diagnostic')
    else:
        dump(path,obj)


def verify(create=False):
    record=load(PUBLIC/'diagnostic.json')
    check(load(OLD)['digest']==record['digest'],'Diagnostic weights')
    train=load(PUBLIC/'video_training.json')
    seen={q['stem'] for k in ('fit','dev') for r in train[k] for q in r['items']}
    rows=lines(PUBLIC/'video.jsonl')
    groups={}
    for group in ('all','fresh','repeat'):
        values=[]
        for r,ref in zip(rows,record['records'],strict=True):
            check(r['source']==ref['source'],'Source order')
            one=[]
            for q,c,p in zip(r['items'],ref['context'],ref['prior'],strict=True):
                if group!='all' and (q['stem'] in seen)!=(group=='repeat'):
                    continue
                one.append([int(np.argmax(z)==q['y']) for z in [c,p,q['z']['stats'],q['z']['kept']]])
            if one:
                values.append(np.array(one))
        x=np.vstack(values)
        a=np.stack([v.sum(0) for v in values])
        d=a[:,-1:]-a[:,:-1]
        n=np.array(list(map(len,values)))
        rng=np.random.default_rng(3201)
        draws=[]
        for _ in range(20):
            ids=rng.integers(len(values),size=(500,len(values)))
            draws.append(d[ids].sum(1)/n[ids].sum(1)[:,None])
        ci=100*np.percentile(np.vstack(draws),[2.5,97.5],axis=0)
        groups[group]=dict(n=len(x),kept=int(x[:,-1].sum()))
        for j,k in enumerate(('context','prior','stats')):
            v=x[:,-1]-x[:,j]
            groups[group][k]=dict(hits=int(x[:,j].sum()),fixed=int(sum(v==1)),broken=int(sum(v==-1)),
                                  pp=float(100*v.mean()),ci=ci[:,j].tolist())
    p=PUBLIC/'attribution.json'
    if create and not p.exists():
        dump(p,groups)
    check(groups==load(p),'Changed effects')
    return groups


def polarity(create=False):
    """Check yes/no bias after decoding the order of the two choices."""
    p=PUBLIC/'polarity.json'
    rows=lines(PUBLIC/'image.jsonl')
    if create:
        refs=load(Path('data/r32/image_confirm.json'))
        order=[]
        for a,b in zip(refs,rows,strict=True):
            check(a['sha']==b['sha'],'Image order')
            for q,t in zip(a['questions'],b['items'],strict=True):
                check(q['answer_id']==t['y'] and set(q['options'])=={'yes','no'},'Binary response')
                order.append(q['options'].index('yes'))
    else:
        order=load(p)['order']
    data=[q for r in rows for q in r['items']]
    check(len(order)==len(data) and set(order)=={0,1},'Binary mapping')
    yes=np.array(order)==np.array([q['y'] for q in data])
    out=dict(order=order,positive=int(yes.sum()),negative=int((~yes).sum()),stats={})
    for k in data[0]['z']:
        pos=np.array(order)==np.array([np.argmax(q['z'][k]) for q in data])
        out['stats'][k]=dict(positive=int(pos.sum()),true_positive=int((pos&yes).sum()),
                             true_negative=int((~pos&~yes).sum()))
    if create and not p.exists():
        dump(p,out)
    check(load(p)==out,'Polarity drift')
    return out['stats']


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--build',action='store_true')
    create=p.parse_args().build
    if create:
        build()
    for g,r in verify(create).items():
        print('Exploratory video',g,r)
    print('Exploratory image',polarity(create))
