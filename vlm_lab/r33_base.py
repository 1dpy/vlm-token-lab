"""Locked full-model yes/no readout. No paired input, label, option order or source ID."""
import argparse,gc
from pathlib import Path
import torch
from PIL import Image,ImageOps
from .r33_data import OUT,PUBLIC,read,open_image,lock,check,load
from .temporal_data import fingerprint
from .download import checksum

END='\nAnswer with Yes or No only.'


def answer(tok,z):
    # Marginalize over casing and a possible space after the chat boundary.
    codes=[[tok.encode(prefix+word,add_special_tokens=False)
            for prefix in ('',' ') for word in (label,label.lower())] for label in ('No','Yes')]
    check(all(len(c)==1 for group in codes for c in group),'Non-atomic answer')
    indices=torch.tensor([[c[0] for c in group] for group in codes],device=z.device)
    return z.float()[indices].logsumexp(-1).tolist()


def small(engine,im,stem):
    ids,_=engine.prompt(stem+END,[0])
    v=engine.encode([im])[0]
    args=engine.inputs(ids,v,list(range(64)))
    z=engine.net(**args,use_cache=False,logits_to_keep=1).logits[0,-1]
    return answer(engine.tok,z)


def encode(m,im):
    padded=ImageOps.pad(im,(448,448),color=(128,128,128))
    batch=m.proc.image_processor(images=[padded],min_pixels=448**2,max_pixels=448**2,return_tensors='pt')
    thw=batch.image_grid_thw
    check(thw.tolist()==[[1,32,32]],'Input resolution')
    v,=m.model.get_image_features(batch.pixel_values.cuda(),thw.cuda())
    check(len(v)==256,'Visual budget')
    return v,thw


def prompt(m,visual,stem):
    v,thw=visual
    question=stem+END
    content=[dict(type='image'),dict(type='text',text=question)]
    text=m.proc.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True)
    text=text.replace(m.proc.image_token,m.proc.image_token*len(v))
    start=text.rindex(question)
    tokens=m.proc.tokenizer(text,return_offsets_mapping=True,add_special_tokens=False)
    idx=[i for i,(a,b) in enumerate(tokens.offset_mapping) if b>start and a<start+len(stem)]
    first=tokens.input_ids.index(m.proc.image_token_id)
    check(idx and idx[0]>=first+256 and tokens.input_ids.count(m.proc.image_token_id)==256,'Prompt')
    ids=torch.tensor([tokens.input_ids])
    pos=m.model.get_rope_index(input_ids=ids,image_grid_thw=thw)[0].cuda()
    x=m.lm.embed_tokens(ids.cuda())
    x[0,first:first+256]=v.to(x.dtype)
    return x,pos,first,slice(idx[0],idx[-1]+1)


def full(m,visual,stem):
    x,pos,_,_=prompt(m,visual,stem)
    # This is one sequence. The temporal component of 3D positions repeats
    # over the image and is not a packed-sequence boundary indicator.
    mask=torch.ones(x.shape[:2],device=x.device,dtype=torch.long)
    h=m.lm(inputs_embeds=x,attention_mask=mask,position_ids=pos,use_cache=False).last_hidden_state
    return answer(m.proc.tokenizer,m.net.lm_head(h[:,-1:])[0,0])


def native(m,im,stem):
    content=[dict(type='image'),dict(type='text',text=stem+END)]
    text=m.proc.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True)
    padded=ImageOps.pad(im,(448,448),color=(128,128,128))
    inputs=m.proc(text=[text],images=[padded],return_tensors='pt').to('cuda')
    check(inputs.image_grid_thw.tolist()==[[1,32,32]],'Native image size')
    z=m.net(**inputs,use_cache=False,logits_to_keep=1).logits[0,-1]
    return answer(m.proc.tokenizer,z)


def plan(phase):
    import transformers
    from .get_qwen import MODEL,SPEC
    from .get_video import MODEL as SMALL
    names=['r33_base','r33_data','qwen_chat','media']
    meta=dict(code={n:fingerprint(Path(__file__).with_name(n+'.py')) for n in names},
              policy=fingerprint(Path('docs/33-protocol.md')),
              inputs=fingerprint(PUBLIC/(phase+'_inputs.json')),
              gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),transformers=transformers.__version__)
    for key,root,assets in [('qwen',MODEL,SPEC['files']),('smol',SMALL,load(Path(__file__).with_name('video_files.json'))['files'])]:
        if phase=='dev':
            check(all(checksum(root/Path(f).name)==h for f,h in assets.items()),'Model integrity')
        meta[key]=list(assets.values())
    if phase=='confirm':
        prior=load(PUBLIC/'dev_base.json')
        check(all(prior[k]==v for k,v in meta.items() if k!='inputs'),'Changed base code')
    p=PUBLIC/(phase+'_base.json')
    lock(p,meta)
    return fingerprint(p)


def gate(data,rows):
    hits=[]
    for z,r in zip(data,rows,strict=True):
        hits.append([int(x[1]>x[0])==im['y'] for x,im in zip(z['full'],r['images'],strict=True)])
    n=len(hits)
    count=sum(map(sum,hits))
    both=sum(map(all,hits))
    return dict(n=n,hits=count,both=both,advance=count>=1.2*n and both>=.30*n)


def execute(phase,mode,model,tag):
    rows=read(phase)
    results=[]
    for i,r in enumerate(rows):
        p=OUT/phase/('visible_'+mode)/(str(i)+'.json')
        if p.exists():
            rec=load(p)
            check(rec['tag']==tag,'Stale model')
        else:
            stem=r['question']
            if mode=='smol' and phase=='dev' and (PUBLIC/'mask_audit.json').exists():
                audit=load(PUBLIC/'mask_audit.json')
                check(audit['dev_base']['inputs']==fingerprint(PUBLIC/'dev_inputs.json'),'Old dev sources')
                rec=dict(smol=audit['dev_smol'][i]['smol'])
            elif mode=='smol':
                rec=dict(smol=[small(model,open_image(im),stem) for im in r['images']])
            else:
                rec=dict(full=[full(model,encode(model,open_image(im)),stem) for im in r['images']],
                         gray=full(model,encode(model,Image.new('RGB',(448,448),(128,128,128))),stem))
                if i<2:
                    for im,score in zip(r['images'],rec['full'],strict=True):
                        check(score==native(model,open_image(im),stem),'Native Qwen score mismatch')
                    rec['native']=True
            rec['tag']=tag
            lock(p,rec)
        results.append(rec)
        if i==0 or (i+1)%16==0:
            print(phase,mode,i+1,len(rows),flush=True)
    lock(PUBLIC/(phase+'_'+mode+'.json'),results)
    if mode=='qwen' and phase=='dev':
        check(any(x['full'][0]!=x['full'][1] for x in results),'No visual response')
        decision=gate(results,rows)
        lock(PUBLIC/'gate.json',decision)
        print('Development',decision,flush=True)
    return results


@torch.inference_mode()
def run(phase):
    from .qwen_chat import QwenChat
    from .media import VideoRunner
    tag=plan(phase)
    torch.set_num_threads(3)
    for mode,cls in [('smol',VideoRunner),('qwen',QwenChat)]:
        if (PUBLIC/(phase+'_'+mode+'.json')).exists():
            continue
        engine=cls()
        execute(phase,mode,engine,tag)
        del engine
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['dev','confirm'])
    run(p.parse_args().phase)
