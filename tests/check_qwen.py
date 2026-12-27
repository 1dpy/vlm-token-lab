"""Optional CUDA check against native greedy generation, including a no-pruning path."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vlm_lab import qwen_chat
from vlm_lab.evidence import Plan
from vlm_lab.studio_io import decode, sample


def keep_all(visual,*args,**kwargs):
    return Plan(list(range(len(visual))),[],[],None,None)


@torch.inference_mode()
def main():
    run=qwen_chat.QwenChat()
    for kind,q,history in [
        ("image","那它是什么形状的？",[("桌上的食物叫什么？","披萨。")]),
        ("video","画面里那些旋转的东西叫什么？",[]),
    ]:
        frames,times=decode(kind,sample(kind))
        # A uniform one-second interval per temporal pair makes native and
        # custom coordinates directly comparable, independent of clip length.
        if kind=="video":
            times=[i/2 for i in range(8)]
        inputs=qwen_chat.media_batch(run.proc,kind,frames)
        thw=inputs[kind+"_grid_thw"]
        count=int(thw[0].prod())//4
        ids,first,span,used=qwen_chat.prompt(run.proc,kind,count,times,q,history)
        assert used==len(history)
        assert run.proc.tokenizer.decode(ids[0,span])==q
        if kind=="video":
            inputs["second_per_grid_ts"]=torch.tensor([1.])
        ids=ids.cuda()
        native=run.net.generate(**inputs.to("cuda"),input_ids=ids,attention_mask=torch.ones_like(ids),
                                do_sample=False,temperature=None,max_new_tokens=24)
        expected=run.proc.tokenizer.decode(native[0,len(ids[0]):],skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False).strip()
        # Check both the full branch and the split layers with identity selection.
        with patch.object(qwen_chat,"make_plan",keep_all):
            result=run.chat(kind,frames,times,q,history,24,True,{},lambda x:None)
        assert result["compact"]["kept"]==list(range(count))
        for branch in ("full","compact"):
            got=result[branch]["text"]
            assert got==expected,(kind,branch,expected,got)
        print(kind,count,expected,"native = full = all kept",flush=True)


if __name__=="__main__":
    main()
