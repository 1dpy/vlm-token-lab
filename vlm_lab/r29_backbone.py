"""Resource diagnostic. Four-bit alternative on the development set only."""
import torch
from PIL import ImageOps
from .qwen_chat import QwenChat,position_ids,stamp
from .get_qwen import MODEL,SPEC
from .download import checksum
from .r29_cache import media
from .r29_data import ROOT,OUT,load,dump,check,key
from .r27_cache import prompt


def predict(m,visual,t,q):
    text,letters=prompt(q["question"],q["options"])
    content=[{"type":"video"},{"type":"text","text":text}]
    rendered=m.proc.apply_chat_template([dict(role="user",content=content)],tokenize=False,
                                         add_generation_prompt=True)
    n=len(visual.values)
    marker=m.proc.video_token
    tok=m.proc.tokenizer
    ids=tok(rendered.replace(marker,marker*n),add_special_tokens=False,return_tensors="pt").input_ids
    first=ids[0].tolist().index(m.proc.video_token_id)
    check(ids[0].tolist().count(m.proc.video_token_id)==n,"Visual sequence")
    pos=position_ids(m.model,ids,"video",visual.thw,t,first,visual.grid).cuda()
    h=m.lm.embed_tokens(ids.cuda())
    h[0,first:first+n]=visual.values.to(h.dtype)
    out=m.lm(inputs_embeds=h,position_ids=pos,use_cache=False).last_hidden_state[:,-1:]
    codes=[tok.encode(c,add_special_tokens=False) for c in letters]
    check(all(len(c)==1 for c in codes),"Answer codes")
    return m.net.lm_head(out)[0,0,[c[0] for c in codes]].float().tolist()


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    check(all(checksum(MODEL/k)==v for k,v in SPEC["files"].items()),"Model files")
    torch.cuda.reset_peak_memory_stats()
    m=QwenChat()
    records=[]
    for i,r in enumerate(load(ROOT/"dev.json")):
        f,t,h,_=media(r)
        def encode():
            return m.encode("video",[ImageOps.pad(im,(308,308),color=(128,128,128)) for im in f])
        if not i:
            predict(m,encode(),t,r["questions"][0])
        start=stamp()
        visual=encode()
        first=predict(m,visual,t,r["questions"][0])
        ms=round((stamp()-start)*1000,3)
        scores=[first]+[predict(m,visual,t,q) for q in r["questions"][1:]]
        records.append(dict(source=key(r["name"]),sha=h,tokens=len(visual.values),ms=ms,scores=scores))
        if i%8==7 or i==0:
            print("development",i+1,len(visual.values),ms,flush=True)
    dump(OUT/"diagnostic.json",dict(records=records,peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
