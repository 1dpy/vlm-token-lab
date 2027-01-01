"""Read-only R35 report. HTTP and portable exports contain numeric records only."""
from pathlib import Path
import argparse
import json

from .revision import REVISION
from .r35_results import PUBLIC, STUDY, load, verify


def render(local=False):
    meta = load(PUBLIC/'inputs.json')['rows']
    records = load(STUDY/'confirm.json')
    if local:
        from .r35_data import read, decode
        original = read()
    items = []
    for i, pair in enumerate(meta):
        for j, source in enumerate(pair['sources']):
            d = records[2*i+j]
            scores = d['scores']
            row = dict(pair=i+1, group=pair['group'], y=source['y'], a=d['anchors'],
                       old=scores['r34']['idx'], new=scores['candidate']['idx'],
                       pred={k:int(v['z'][1]>v['z'][0]) for k,v in scores.items()})
            if local:
                image = original[i]['images'][j]
                decode(image)
                row.update(question=original[i]['question'], image='../data/r35/'+image['name']+'.jpg')
            items.append(row)
    data = dict(items=items, result=load(STUDY/'summary.json'), dev=load(PUBLIC/'selection.json'),
                ms=[x['ms'] for x in load(STUDY/'times.json')])
    value = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',',':')).replace('<','\\u003c')
    return Path(__file__).with_suffix('.html').read_text('utf8').replace('__SHA__',REVISION).replace('/*DATA*/null',value)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--local',action='store_true')
    local=p.parse_args().local
    verify()
    dest=Path('runs')/('35 本机选区叠图.html' if local else '35 自适应选区.html')
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(render(local),'utf8')
    print(dest)
