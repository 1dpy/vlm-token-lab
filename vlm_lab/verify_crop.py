"""Compare two candidate regions in both presentation orders."""
from .grounding import iou
from .zoom import region


def conflict(a,b):
    return bool(a and b and iou(a,b)<.5)


def compare_pair(run,image,desc,boxes,roi=None):
    """Two mirrored layouts remove a fixed preference for the left or right slot."""
    import torch
    from PIL import Image,ImageOps
    tok=run.proc.tokenizer
    left,right=[tok.encode(k,add_special_tokens=False) for k in ("左","右")]
    if len(left)!=1 or len(right)!=1:
        raise ValueError("Expected single-token directions")
    patches=[]
    for b in boxes:
        if roi:
            b=[(v-roi[j%2])/(roi[j%2+2]-roi[j%2]) for j,v in enumerate(b)]
        patch=region(image,b,.18 if desc.activity else .04)
        patches.append(ImageOps.pad(patch.convert("RGB"),(336,448),color=(120,120,120)))
    prompt=f"左右各有一张照片。哪一张的主体更符合“{desc.label}”？只回答左或右。"
    preferences=[]
    for k in (0,1):
        canvas=Image.new("RGB",(686,448),"white")
        canvas.paste(patches[k],(0,0))
        canvas.paste(patches[1-k],(350,0))
        visual=run.encode("image",[canvas])
        args,_=run.prepare(visual,"image",[0.],prompt,[],"")
        seq,embed,pos=args[:3]
        state=run.lm(inputs_embeds=embed,position_ids=pos,use_cache=False,
                     attention_mask=torch.ones_like(seq)).last_hidden_state
        logits=run.net.lm_head(state[:,-1]).float()[0]
        preferences.append((1-2*k)*float(logits[right[0]]-logits[left[0]]))
    return preferences


def prefer_local(scores):
    return bool(scores and min(scores)>0)


def study(confirm=False):
    import json
    import torch
    from .attribute_results import build, trials
    from .attribute_data import EXTRA,DEST,OUT
    from .attribute_study import previous, image
    from .attributes import description
    from .qwen_chat import QwenChat
    jobs=[]
    for r in trials(build(confirm)):
        a,b=(r["boxes"][k] for k in ("previous","zoom"))
        if conflict(a,b):
            jobs.append((r["image"],r["index"],description(r["query"]),a,b))
    path=(OUT/"confirm" if confirm else OUT)/"layout.jsonl"
    done=previous(path)
    assert [(v["image"],v["index"]) for v in done]==[v[:2] for v in jobs[:len(done)]]
    if len(done)==len(jobs):
        return
    torch.set_num_threads(4)
    run=QwenChat()
    with torch.inference_mode(),path.open("a",encoding="utf8") as f:
        for i,(key,j,d,a,b) in enumerate(jobs[len(done):],len(done)+1):
            scores=compare_pair(run,image(key,EXTRA if confirm else DEST),d,[a,b])
            print(json.dumps(dict(image=key,index=j,scores=scores)),file=f,flush=True)
            print(i,len(jobs),key,d.label,scores,flush=True)


if __name__=="__main__":
    import sys
    study("--confirm" in sys.argv)
