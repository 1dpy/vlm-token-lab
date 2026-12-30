"""Standalone paired viewer. HTTP rendering is numerical only."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
from .revision import REVISION
from .r33_results import PUBLIC,METHODS,get,load,check,verify


def render(local=False,token=None):
    result=load(PUBLIC/'summary.json')
    if local:
        from PIL import ImageOps
        from .r33_data import read,open_image
        original=read('confirm')
    rows=[]
    for i,(r,small,q,compact) in enumerate(
                  zip(get('confirm','inputs')['rows'],get('confirm','smol'),get('confirm','qwen'),
                      get('confirm','compressed'),strict=True)):
        pair=dict(id=i+1,g=r['group'],y=[v['y'] for v in r['sources']],items=[])
        if local:
            pair['question']=original[i]['question']
        for j,a in enumerate(compact['items']):
            vectors=[small['smol'][j],q['gray'],q['full'][j]]+[a[k]['z'] for k in METHODS[3:]]
            part=dict(margin=[z[1]-z[0] for z in vectors],kept=a['drop']['idx'],uniform=a['uniform']['idx'],
                      counts=a['selective']['counts'])
            if local:
                raw=BytesIO()
                im=ImageOps.pad(open_image(original[i]['images'][j]),(448,448),color=(128,128,128))
                im.resize((320,320)).save(raw,'JPEG',quality=82)
                part['image']='data:image/jpeg;base64,'+base64.b64encode(raw.getvalue()).decode('ascii')
            pair['items'].append(part)
        rows.append(pair)
    check(len(rows)==result['confirm']['pairs'],'Bad sample')
    data=json.dumps(dict(rows=rows,stats=result,methods=METHODS),ensure_ascii=False,allow_nan=False,
                    separators=(',',':')).replace('<','\\u003c')
    page=Path(__file__).with_suffix('.html').read_text('utf8').replace('__SHA__',REVISION)
    if token:
        widget=Path(__file__).with_name('r33_live.html').read_text('utf8')
        page=page.replace('<!--LIVE-->',widget.replace('/*TOKEN*/null',json.dumps(token)))
    return page.replace('/*DATA*/null',data)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--local',action='store_true')
    local=p.parse_args().local
    verify()
    f=Path('runs')/('33 本机同题换图.html' if local else '33 同题换图.html')
    f.parent.mkdir(exist_ok=True,parents=True)
    f.write_text(render(local),'utf8')
    print(f)
