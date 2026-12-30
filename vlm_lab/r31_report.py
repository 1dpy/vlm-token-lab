"""Offline, numerical by default. Frame previews require local authorized source files."""
import argparse
import json
from pathlib import Path
from .r31_results import verify,load,lines,PUBLIC
from .revision import REVISION


def build(local=False):
    stats=verify()
    entries=load(PUBLIC/'confirm_inputs.json')['rows']
    results=lines(PUBLIC/'confirm.jsonl')
    bundle=[]
    if local:
        from .r31_audit import read,records
        from .r30_report import thumbnail
        raw=records()['confirm']
    for i,(e,r) in enumerate(zip(entries,results,strict=True)):
        row=dict(id=i+1,g=e['group'],y=e['labels'],order=e['order'],delta=e['delta'],
                 values=[[v['scores'] for v in clip] for clip in r['clips']],
                 x=[c[0]['center'] for c in r['clips']])
        if local:
            f=read('confirm',i,raw[i],e)
            row.update(question=raw[i]['question'],options=raw[i]['options'],
                       images=[[thumbnail(a) for a in series[[0,3,5,7]]] for series in f])
        bundle.append(row)
    text=Path(__file__).with_suffix('.html').read_text('utf8')
    style=Path(__file__).with_name('r30_report.html').read_text('utf8').split('<style>')[1].split('</style>')[0]
    data=json.dumps(dict(stats=stats,rows=bundle),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    out=Path('runs')/('31 本机三段画面.html' if local else '31 水平位移三元组.html')
    out.parent.mkdir(exist_ok=True)
    out.write_text(text.replace('__STYLE__',style).replace('__SHA__',REVISION).replace('/*DATA*/null',data.replace('<','\\u003c')),'utf8')
    print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--local',action='store_true')
    build(p.parse_args().local)
