"""Recheck the R29 development-only Qwen diagnostic by changing only mask visibility."""
import torch
from PIL import ImageOps
from .r29_backbone import QwenChat,predict,media,ROOT,key
from .r33_data import load,lock,check,PUBLIC,OUT
from .temporal_data import fingerprint
from pathlib import Path


def explicit(module,args,kwargs):
    x=kwargs['inputs_embeds']
    check(kwargs.get('attention_mask') is None,'Original call changed')
    kwargs['attention_mask']=torch.ones(x.shape[:2],device=x.device,dtype=torch.long)
    return args,kwargs


@torch.inference_mode()
def audit():
    torch.set_num_threads(3)
    m=QwenChat()
    old=load(Path('examples/correctness/diagnostic.json'))['records']
    records=[]
    for i,(r,prev) in enumerate(zip(load(ROOT/'dev.json'),old,strict=True)):
        images,t,h,_=media(r)
        check(prev['source']==key(r['name']) and prev['sha']==h,'Development mismatch')
        path=OUT/'video'/f'{i}.json'
        if path.exists():
            record=load(path)
        else:
            visual=m.encode('video',[ImageOps.pad(im,(308,308),color=(128,128,128)) for im in images])
            check(len(visual.values)==prev['tokens'],'Input length changed')
            check(predict(m,visual,t,r['questions'][0])==prev['scores'][0],'Original parity')
            hook=m.lm.register_forward_pre_hook(explicit,with_kwargs=True)
            try:
                z=[predict(m,visual,t,q) for q in r['questions']]
            finally:
                hook.remove()
            record=dict(source=prev['source'],sha=h,scores=z)
            lock(path,record)
        records.append(record)
        if i%8==7:
            print('R29 mask audit',i+1,flush=True)
    lock(PUBLIC/'video_audit.json',dict(records=records,original=fingerprint(Path('examples/correctness/diagnostic.json'))))


if __name__=='__main__':
    audit()
