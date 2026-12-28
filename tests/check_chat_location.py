"""Development diagnostics for ten manually named GQA targets, one prediction per query."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vlm_lab.qwen_chat import QwenChat
from vlm_lab.studio_io import decode

# Source question IDs and Chinese search phrases. No coordinates in the prompts.
TARGETS={"04932395":"叉子","061024791":"女孩","10960369":"花盆","187398":"网球拍",
         "04246211":"左边的花瓶","10947342":"香蕉","10947406":"蜥蜴",
         "0492921":"水桶","17719549":"标志","05177599":"墙上的画"}


def iou(box,reference):
    x,y,w,h=reference
    a,b,c,d=box
    overlap=max(0,min(x+w,c)-max(x,a))*max(0,min(y+h,d)-max(y,b))
    return overlap/(w*h+(c-a)*(d-b)-overlap)


def main():
    run=QwenChat()
    run.use_detector=False  # Reproduce the original Qwen-only baseline.
    base=Path("data/gqa")
    records=json.loads((base/"pairs.json").read_bytes())
    results=[]
    for image in records:
        if image["split"]!="dev":
            continue
        for item in image["items"]:
            qid=item["qid"]
            if qid not in TARGETS:
                continue
            frames,times=decode("image",(base/(image["image"]+".jpg")).read_bytes())
            query=TARGETS[qid]+"在哪里？"
            out=run.chat("image",frames,times,query,[],8,False,{},lambda _:None,mode="locate")
            box=out["boxes"][0]["box"] if out["boxes"] else None
            score=iou(box,item["box"]) if box else 0.
            results.append(dict(qid=qid,query=query,box=box,iou=round(score,5)))
            print(qid,query,box,round(score,5),flush=True)
    assert len(results)==len(TARGETS)
    Path("runs/chat-location.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print("IoU >= 0.5",sum(r["iou"]>=.5 for r in results),"/",len(results))


if __name__=="__main__":
    main()
