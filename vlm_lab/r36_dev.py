"""Check the single proposed algorithm on historical development data only."""
from pathlib import Path
from .r35_dev import validate
from .r36_data import OUT, PUBLIC, prior, load, check, lock, direction
from .temporal_data import fingerprint


def build_model():
    import torch
    from .axis_evidence import AxisRunner
    from .download import checksum
    from .get_qwen import MODEL, SPEC
    from .qwen_chat import QwenChat
    check(all(checksum(MODEL/Path(f).name)==h for f,h in SPEC['files'].items()), 'Model drift')
    torch.set_num_threads(3)
    return AxisRunner(QwenChat())


def design():
    base = Path(__file__).parent
    files = ['r36_dev','r36_data','axis_evidence','adaptive_retention','qwen_replay','llava',
             'selective_evidence','qwen_chat','r33_base','r35_data','r35_dev','r34_dev']
    return dict(policy=fingerprint(Path('docs/36-protocol.md')),weights=fingerprint(base/'qwen_files.json'),
                developer=fingerprint(prior.PUBLIC/'dev.json'),
                code={k:fingerprint(base/(k+'.py')) for k in files})


def routes(a,b,fixed):
    for info in (a,b):
        validate(info)
        check(len(info['slots'])==8 and set(info['slots'])<=set(info['idx']), 'Role allocation')
        check(set(fixed)<=set(info['idx']) and set(fixed).isdisjoint(info['slots']), 'Anchor violation')
    axis,roles = a['axis'],a['roles']
    check(axis==b['axis'] and roles==b['roles'] and axis in ('x','y') and roles in (1,2),'Role change')
    size = 4//roles
    for i,index in enumerate(a['slots']):
        location = index%16 if axis=='x' else index//16
        check((location>=8)==bool((i//size)%2), 'Wrong half')
    for info in (a,b):
        for start in range(0,8,2*size):
            check(len(set(info['slots'][start:start+2*size]))==2*size, 'Duplicate inside role')


def accuracy(records):
    ref = load(prior.PUBLIC/'dev.json')
    tag = fingerprint(PUBLIC/'design.json')
    hits = dict(r34=0,roles=0,axis=0)
    ids = set()
    for r in records:
        i = r['index']
        check(i not in ids and r['tag']==tag and r['sha']==ref[i]['sha'], 'Developer mismatch')
        ids.add(i)
        base = ref[i]['scores']['r34']
        check(set(r['fixed'])<=set(base['idx']) and len(set(r['fixed']))==16, 'Development anchors')
        routes(r['axis'],r['roles'],r['fixed'])
        for name in hits:
            a,b = (base if name=='r34' else r[name])['z']
            hits[name]+=int(int(b>a)==ref[i]['y'])
    return dict(n=len(records),hits=hits)


def main():
    import torch
    from .adaptive_retention import anchors
    from .selective_evidence import select
    lock(PUBLIC/'design.json',design())
    tag = fingerprint(PUBLIC/'design.json')
    refs = load(prior.PUBLIC/'dev.json')
    m = build_model()
    records = []
    for i,(root,x,q,qid,y) in enumerate(prior.developer()):
        if direction(q) is None:
            continue
        meta = prior.dev_record(x,q,qid,y)
        check(all(refs[i][k]==v for k,v in meta.items()), 'Source drift')
        p = OUT/'dev'/f'{i}.json'
        if not p.exists():
            im = prior.decode(x,root)
            rec = {k:m.predict(im,q,k) for k in ('axis','roles')}
            num = str(rec['axis']['roles'])
            r = m.graphs['guard'].args[4]
            check(torch.equal(m.graphs['axis'+num].args[0],m.graphs['roles'+num].args[0]),'Changed base response')
            check(select(r).tolist()==refs[i]['scores']['r34']['idx'], 'Reference selection drift')
            check(not m.fallbacks, 'Fallback')
            lock(p,dict(tag=tag,index=i,sha=x['sha'],fixed=anchors(r).tolist(),**rec))
        records.append(load(p))
        if len(records)==1 or len(records)%16==0:
            print('Developer',len(records),flush=True)
    score = accuracy(records)
    lock(PUBLIC/'dev.json',dict(records=records,score=score))
    print('One fixed method',score,flush=True)


if __name__=='__main__':
    main()
