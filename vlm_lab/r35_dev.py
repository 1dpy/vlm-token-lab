"""Developer-only prespecified selection. No confirmation loader or label used."""
from pathlib import Path

import numpy as np

from .r27_results import load, check, fingerprint
from .r32_data import lock
from .r35_data import developer, decode, dev_record, OUT, PUBLIC

CANDIDATES = ('coverage', 'contrast')
DEV = ('r34', *CANDIDATES)


def specification():
    base = Path(__file__).parent
    return dict(protocol=fingerprint(Path('docs/35-protocol.md')),
                code={n:fingerprint(base/(n+'.py')) for n in (
                    'r35_dev', 'r35_data', 'adaptive_retention', 'qwen_replay', 'selective_evidence',
                    'llava', 'qwen_chat', 'r33_base', 'r33_data', 'r34_data', 'r34_dev')},
                weights=fingerprint(base/'qwen_files.json'))


def validate(x):
    z = x['z']
    check(len(z)==2 and np.isfinite(z).all(), 'Invalid logits')
    if 'idx' not in x:
        return
    ids = x['idx']
    check(len(ids)==32 and sorted(set(ids))==ids and 0<=ids[0] and ids[-1]<256, 'Invalid budget')
    check(len({(i//64,i%16//4) for i in ids})==16, 'Missing tile')
    a,b = x['counts']
    check(0<=a<=224 and 0<=b<=min(32,a), 'Invalid fusion')


def overlap(a,b):
    shared = set(a['idx']) & set(b['idx'])
    check(len({(i//64,i%16//4) for i in shared})==16, 'Lost anchor')
    return 32-len(shared)


def decide(data):
    check(len(data)==256 and len({x['sha'] for x in data})==160, 'Missing developer samples')
    check(len({x['qid'] for x in data})==256, 'Question mismatch')
    for x in data:
        check(set(x['scores'])==set(DEV) and x['y'] in (0,1), 'Methods or labels')
        for a in x['scores'].values():
            validate(a)
            overlap(a, x['scores']['r34'])
    y = np.array([x['y'] for x in data])
    stats = {}
    for name in DEV:
        z = np.array([x['scores'][name]['z'] for x in data])
        ok = z.argmax(1)==y
        loss = np.logaddexp(0,(1-2*y)*(z[:,1]-z[:,0])).mean()
        stats[name] = dict(hits=int(ok.sum()), loss=round(float(loss),10),
                           r32=int(ok[:192].sum()), r33=int(ok[192:].sum()))
    best = min(CANDIDATES, key=lambda m:(-stats[m]['hits'],stats[m]['loss']))
    return dict(method=best, improved=stats[best]['hits']>stats['r34']['hits'], stats=stats)


def model():
    import torch
    from .get_qwen import MODEL, SPEC
    from .download import checksum
    from .adaptive_retention import RetentionRunner
    from .qwen_chat import QwenChat
    check(all(checksum(MODEL/Path(f).name)==h for f,h in SPEC['files'].items()), 'Weights changed')
    torch.set_num_threads(3)
    return RetentionRunner(QwenChat())


def run():
    plan = PUBLIC/'design.json'
    lock(plan, specification())
    tag = fingerprint(plan)
    runner = model()
    data = []
    for i,(root,x,q,qid,y) in enumerate(developer()):
        source = dev_record(x,q,qid,y)
        p = OUT/'dev'/f'{i}.json'
        if not p.exists():
            frame = decode(x,root)
            scores = {name:runner.predict(frame,q,name) for name in DEV}
            check(runner.fallbacks==0, 'Unexpected fallback')
            lock(p,dict(**source, scores=scores, tag=tag))
        rec = load(p)
        check(rec['tag']==tag and all(rec[k]==v for k,v in source.items()), 'Stale dev data')
        data.append(rec)
        if i==0 or (i+1)%16==0:
            print('Development', i+1, flush=True)
    lock(PUBLIC/'dev.json', data)
    decision = decide(data)
    lock(PUBLIC/'selection.json',decision)
    print('Selected on development only',decision,flush=True)


if __name__ == '__main__':
    run()
