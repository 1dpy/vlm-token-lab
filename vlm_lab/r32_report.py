"""Build a numerical HTML view or a separate local copy with private thumbnails."""
import argparse
from pathlib import Path
import json
from .r32_results import PUBLIC,verify,lines,SIZES,METHODS
from .revision import REVISION


def build(local=False):
    stats=verify()
    if local:
        from .r32_cache import media,data
        from .r30_report import thumbnail
        import numpy as np
    content={}
    for mode in SIZES:
        prior=json.loads((PUBLIC/(mode+'_training.json')).read_bytes())
        seen={q['stem'] for k in ('fit','dev') for r in prior[k] for q in r['items']}
        if local:
            sources=data(mode,'confirm')
        records=[]
        for i,row in enumerate(lines(PUBLIC/(mode+'.jsonl'))):
            if local:
                r=sources[i]
                ims,_,h,s=media(mode,r)
                if [h,s]!=[row['sha'],row['frames']]:
                    raise ValueError('Media mismatch')
                pics=[thumbnail(np.asarray(im)) for im in ims]
            for j,q in enumerate(row['items']):
                part=dict(source=i+1,num=j+1,fresh=q['stem'] not in seen,y=q['y'],
                          group=q['group'],z=[q['z'][m] for m in METHODS])
                if local:
                    t=r['questions'][j]
                    part.update(question=t['question'],options=t['options'])
                    if not j:
                        part['pictures']=pics
                records.append(part)
        content[mode]=records
    payload=json.dumps(dict(stats=stats,content=content,methods=METHODS),ensure_ascii=False,allow_nan=False,
                       separators=(',',':')).replace('<','\\u003c')
    text=Path(__file__).with_suffix('.html').read_text('utf8')
    out=Path('runs')/('32 本机图像与视频.html' if local else '32 删区信息对照.html')
    out.parent.mkdir(exist_ok=True)
    out.write_text(text.replace('__SHA__',REVISION).replace('/*DATA*/null',payload),'utf8')
    print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--local',action='store_true')
    build(p.parse_args().local)
