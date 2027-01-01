"""R35. Seal once before inference. Resume only complete, matching image records."""
import argparse
from importlib.metadata import version

from .r35_data import OUT, PUBLIC, check, decode, developer, dev_record, lock, read
from .r35_results import METHODS, STUDY, TIMED, fingerprint, load, order, seal


def freeze():
    inputs = [dev_record(x,q,qid,y) for root,x,q,qid,y in developer()]
    for row,d in zip(inputs,load(PUBLIC/'dev.json'),strict=True):
        check(all(d[k]==v for k,v in row.items()),'Developer manifest')
    read()
    lock(STUDY/'plan.json',seal())
    print('Frozen',fingerprint(STUDY/'plan.json'))


def run():
    import torch
    from .r34_dev import timed
    from .r35_dev import model
    from .adaptive_retention import anchors
    from .selective_evidence import select

    path = STUDY/'plan.json'
    plan = load(path)
    check(plan==seal(),'Run does not match freeze')
    tag = fingerprint(path)
    method = plan['method']
    fast = model()

    def predict(im,q,name):
        arm = method if name in ('candidate','drop') else name
        return fast.predict(im,q,arm,fusion=name!='drop')

    root,src,q,_,_ = next(developer())
    im = decode(src,root)
    for _ in range(2):
        for k in METHODS:
            predict(im,q,k)
    print('Built',fast.build_ms,flush=True)
    items = []
    rows = [(x,r['question']) for r in read() for x in r['images']]
    for i,(x,q) in enumerate(rows):
        p = OUT/'confirm'/f'{i}.json'
        if not p.exists():
            frame = decode(x)
            scores = {k:predict(frame,q,k) for k in METHODS}
            # Capture only diagnostics, never feed this information into another arm.
            base = fast.graphs['compact'].args[4]
            check(all(torch.equal(base,fast.graphs[k].args[4]) for k in (method,method+'_drop')),
                  'Response changed across independent passes')
            fixed = anchors(base).tolist()
            check(select(base).tolist()==scores['r34']['idx'], 'Baseline drift')
            check(scores['candidate']['idx']==scores['drop']['idx'], 'Ablation drift')
            check(fast.fallbacks==0, 'Unexpected fallback')
            lock(p,dict(sha=x['sha'],tag=tag,scores=scores,anchors=fixed,fallbacks=fast.fallbacks))
        rec = load(p)
        check(rec['tag']==tag and rec['sha']==x['sha'],'Stale cache')
        items.append(rec)
        if i==0 or (i+1)%16==0:
            print('Images',i+1,len(rows),flush=True)
    lock(STUDY/'confirm.json',items)
    times = []
    for i,(x,q) in enumerate(rows[:48]):
        p = OUT/'times'/f'{i}.json'
        if not p.exists():
            frame = decode(x)
            sample = {k:[] for k in TIMED}
            checked = 0
            for t in range(3):
                for k in order(i,t):
                    pred,ms = timed(predict,frame,q,k)
                    check(pred==items[i]['scores'][k] and not fast.fallbacks,'Timed output drift')
                    sample[k].append(ms)
                    checked += 1
            lock(p,dict(tag=tag,sha=x['sha'],ms=sample,checked=checked))
        rec = load(p)
        check(rec['tag']==tag and rec['sha']==x['sha'],'Stale timing')
        times.append(rec)
        if (i+1)%4==0:
            print('Timing',i+1,len(rows[:48]),flush=True)
    lock(STUDY/'times.json',times)
    p = STUDY/'resources.json'
    if not p.exists():
        lock(p,dict(tag=tag,build=fast.build_ms,peak=torch.cuda.max_memory_allocated(),
                    reserved=torch.cuda.max_memory_reserved(),fallbacks=fast.fallbacks,
                    torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                    transformers=version('transformers'),bnb=version('bitsandbytes')))
    print('Done',tag,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze',action='store_true')
    if parser.parse_args().freeze:
        freeze()
    else:
        run()
