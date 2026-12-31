"""Interactive matched timing report. The optional local form never enters the archive."""
from pathlib import Path
import json
from .r34_results import PUBLIC,verify,load
from .revision import REVISION


def render(token=None):
    base=Path(__file__)
    summary=load(PUBLIC/'summary.json')
    times=[row['ms'] for row in load(PUBLIC/'times.json')]
    widget=''
    if token:
        widget=base.with_name('r33_live.html').read_text('utf8')
        ctrl='<label><input type="checkbox" id="liveReplay" checked> 启用加速</label>　' if summary['adopt'] else ''
        widget=widget.replace('<!--REPLAY-->',ctrl).replace('/*TOKEN*/null',json.dumps(token))
    data=json.dumps([summary,times],allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    return (base.with_suffix('.html').read_text('utf8').replace('__SHA__',REVISION)
            .replace('<!--FORM-->',widget).replace('/*STUDY*/null',data))


if __name__=='__main__':
    verify()
    f=Path('runs/34 推理加速.html')
    f.parent.mkdir(exist_ok=True,parents=True)
    f.write_text(render(),'utf8')
    print(f)
