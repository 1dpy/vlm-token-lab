"""Repeatable checks on frame selection and local OCR. Never modifies benchmark records."""
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .keyframes import select
from .studio_io import SAMPLES, decode_video, positions
from .visual_help import make_reader, read_words


def pulse_audit():
    # One local transient in an otherwise static 6 s control. Use the same
    # deterministic schedule for both methods; no video classifier is involved.
    template=np.full((180,16,24,3),60,dtype=np.uint8)
    stamps=np.arange(len(template))/30
    uniform=positions(stamps)[0]
    static=select(stamps,template)[0]
    rows=[]
    for span in [1,3,6]:
        counts=Counter()
        for start in range(1,len(template)-span):
            features=template.copy()
            features[start:start+span,6:10,11:14]=[244,200,80]
            selected=select(stamps,features)[0]
            equal=np.rint(np.linspace(0,len(template)-1,len(selected))).astype(int)
            for key,indices in [("fixed8",uniform),("adaptive",selected),("matched",equal)]:
                counts[key]+=int(any(start<=i<start+span for i in indices))
            counts["trials"]+=1
            counts["frames"]+=len(selected)
        rows.append(dict(span=span,**counts))
    return dict(static_frames=len(static),pulses=rows)


def clip_audit():
    clips=[]
    with ZipFile(SAMPLES["video"][0]) as z:
        files=sorted(k for k in z.namelist() if k.endswith(".mp4"))
        for j in range(20):
            key=files[j*len(files)//20]
            frames,times,meta=decode_video(z.read(key),adaptive=True)
            assert len(frames)==len(times) and len(frames)%2==0
            assert meta["indices"]==sorted(set(meta["indices"]))
            assert times[0]==0 and meta["indices"][-1]==meta["total"]-1
            clips.append(dict(video=key,selected=len(times),**meta))
    return clips


def card_audit(folder):
    truth=json.loads((folder/"labels.json").read_text(encoding="utf8"))
    with Image.open(folder/"board.png") as im:
        w,h=im.size
        rows=read_words(make_reader(),im.convert("RGB"))
    out=[]
    for item in truth:
        x,y,u,v=item["box"]
        cx,cy=(x+u)/2/w,(y+v)/2/h
        words=[r["text"] for r in rows if r["box"][0]<=cx<=r["box"][2]
               and r["box"][1]<=cy<=r["box"][3]]
        expected=item["text"].replace(" ","")
        out.append(dict(expected=item["text"],matches=words,
                        correct=any(w.replace(" ","")==expected for w in words)))
    return out


def main():
    result=pulse_audit()
    result["clips"]=clip_audit()
    result["card"]=card_audit(Path("runs/reading-card"))
    target=Path("runs/chat-audit.json")
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print("static",result["static_frames"],"pulses",result["pulses"])
    print("20 clips",Counter(row["selected"] for row in result["clips"]))
    print("Exact localized readings",sum(i["correct"] for i in result["card"]),"/",len(result["card"]))


if __name__=="__main__":
    main()
