"""Numerical report with optional local-only picture links."""
import argparse
import json
from pathlib import Path
from .revision import REVISION
from .r36_results import verify, PUBLIC, load, check


def render(local=False):
    rows = load(PUBLIC/'inputs.json')['rows']
    data = load(PUBLIC/'confirm.json')
    if local:
        from .r36_data import read, ROOT, prior
        sources = read()
    cases = []
    for j,(x,d) in enumerate(zip(rows,data,strict=True)):
        check(x['sha']==d['sha'],'Sample mismatch')
        scores=d['scores']
        row=dict(id=j+1,g=x['group'],label=x['y'],fixed=d['anchors'],
                 kept={m:v['idx'] for m,v in scores.items() if 'idx' in v},
                 slots=scores['axis'].get('slots',[]),count=scores['axis'].get('roles',0),
                 answers={m:int(v['z'][1]>v['z'][0]) for m,v in scores.items()})
        if local:
            item=sources[j]
            prior.decode(item,ROOT)
            row.update(question=item['question'],image='../data/r36/'+item['name']+'.jpg')
        cases.append(row)
    stats=load(PUBLIC/'summary.json')
    payload=dict(rows=cases,summary=stats,stability=load(PUBLIC/'stability.json'),dev=load(PUBLIC/'dev.json')['score'],
                 order=load(PUBLIC/'plan.json')['timed'],times=[t['ms'] for t in load(PUBLIC/'times.json')])
    data=json.dumps(payload,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    return Path(__file__).with_suffix('.html').read_text('utf8').replace('__SHA__',REVISION).replace('/*DATA*/null',data)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--local',action='store_true')
    local=p.parse_args().local
    verify()
    dest=Path('runs')/('36 本机空间证据.html' if local else '36 空间关系保护.html')
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(render(local),'utf8')
    print(dest)
