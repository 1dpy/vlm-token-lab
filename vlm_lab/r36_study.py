"""A single preregistered run with safe per-image checkpoints."""
import argparse
from importlib.metadata import version
from .r36_data import PUBLIC, OUT, ROOT, prior, read, check, lock, direction
from .r36_results import METHODS, TIMED, load, fingerprint, seal, order, validate_image


def freeze():
    from .axis_evidence import roles
    # Seal every lexical group count before any new prediction is available.
    groups = []
    for x in read():
        q = x['question']
        match = direction(q)
        groups.append(len(roles(q,match)[1]) if match else 0)
    lock(PUBLIC/'spans.json',groups)
    selected = [i for i,(_,x,q,qid,y) in enumerate(prior.developer()) if direction(q)]
    check([r['index'] for r in load(PUBLIC/'dev.json')['records']]==selected, 'Missing development examples')
    lock(PUBLIC/'plan.json',seal())
    print('Frozen',fingerprint(PUBLIC/'plan.json'),flush=True)


def run():
    import torch
    from .adaptive_retention import anchors
    from .r36_dev import build_model
    from .r34_dev import timed
    from .selective_evidence import select

    path = PUBLIC/'plan.json'
    plan = load(path)
    check(plan==seal(),'Plan drift')
    tag = fingerprint(path)
    rows = read()
    spans = load(PUBLIC/'spans.json')
    runner = build_model()
    for root,x,q,_,_ in prior.developer():
        if direction(q):
            frame = prior.decode(x,root)
            for method in METHODS:
                runner.predict(frame,q,method)
            if len(runner.graphs)==9:
                break
    check(len(runner.graphs)==9,'Uninitialized graph')
    print('Prepared',tag,runner.build_ms,flush=True)

    items = []
    for i,x in enumerate(rows):
        p = OUT/'confirm'/f'{i}.json'
        if not p.exists():
            frame = prior.decode(x,ROOT)
            scores = {k:runner.predict(frame,x['question'],k) for k in METHODS}
            r = runner.graphs['compact'].args[4]
            check(select(r).tolist()==scores['r34']['idx'],'Baseline mismatch')
            if 'axis' in scores['axis']:
                arms = [runner.graphs[m+str(scores[m]['roles'])].args for m in ('axis','roles')]
                check(all(torch.equal(t[0],r) for t in arms),'Question drift')
                check(all(torch.equal(a,b) for a,b in zip(*arms,strict=True)),'Role input mismatch')
            record = dict(sha=x['sha'],tag=tag,anchors=anchors(r).tolist(),scores=scores,fallbacks=runner.fallbacks)
            validate_image(x,record,tag,spans[i])
            lock(p,record)
        rec = load(p)
        validate_image(x,rec,tag,spans[i])
        items.append(rec)
        if i==0 or (i+1)%16==0:
            print('Images',i+1,len(rows),flush=True)
    lock(PUBLIC/'confirm.json',items)

    times = []
    for i,j in enumerate(plan['timed']):
        p = OUT/'times'/f'{i}.json'
        x = rows[j]
        if not p.exists():
            frame = prior.decode(x,ROOT)
            sample = {k:[] for k in TIMED}
            count = 0
            for t in range(3):
                for k in order(i,t):
                    result,ms = timed(runner.predict,frame,x['question'],k)
                    check(result==items[j]['scores'][k] and not runner.fallbacks,'Timing output drift')
                    sample[k].append(ms)
                    count += 1
            lock(p,dict(tag=tag,sha=x['sha'],ms=sample,checked=count))
        rec = load(p)
        check(rec['tag']==tag and rec['sha']==x['sha'],'Timing drift')
        times.append(rec)
        if (i+1)%4==0:
            print('Timing',i+1,48,flush=True)
    lock(PUBLIC/'times.json',times)
    p = PUBLIC/'resources.json'
    if not p.exists():
        lock(p,dict(tag=tag,build=runner.build_ms,peak=torch.cuda.max_memory_allocated(),
                    reserved=torch.cuda.max_memory_reserved(),fallbacks=runner.fallbacks,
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
