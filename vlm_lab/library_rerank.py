"""Optional, candidate-only photo verification. No query or picture is sent off device."""
from collections import OrderedDict
from hashlib import sha256
from io import BytesIO
import math
import re
import time

import numpy as np
from PIL import Image, ImageOps

from . import get_qwen

LIMIT = 4
MAX_LEAD = .022
MIN_FREE_MIB = 4800
METHODS = ("off", "light", "qwen")


def eligible(rows, query):
    if len(rows)<2:
        return "few"
    if not all(r["kind"]=="album" for r in rows):
        return "scope"
    if len(re.sub(r"[\W_]", "", query))<4:
        return "short"
    if rows[0]["similarity"]-rows[1]["similarity"] > MAX_LEAD+1e-7:
        return "lead"
    return ""


def clauses(query):
    pieces=re.split(r"[，,;；。]|(?:左边|右边|旁边|后面|前面|上面|下面)有|以及|同时还有",query)
    pieces=list(dict.fromkeys(x.strip() for x in pieces if len(x.strip())>=3))
    return pieces[:3] if len(pieces)>1 else []


def color_score(image,query):
    # A missing color is negative evidence. Its mere presence cannot establish
    # which object it belongs to, so it earns no bonus.
    hsv=np.asarray(image.resize((72,72)).convert("HSV"),dtype=np.float32)
    h,s,v=hsv.transpose(2,0,1)
    if "黑白照" in query or "黑白相片" in query:
        return -.018*min(1.,float((s>42).mean())/.12)
    hue={"红":0,"橙":21,"黄":42,"绿":85,"蓝":160,"紫":198,"粉":235}
    checks=[]
    for c in set(re.findall(r"([红橙黄绿蓝紫粉黑白灰])色",query)):
        if c in hue:
            delta=np.abs(h-hue[c])
            mask=(np.minimum(delta,256-delta)<(25 if c in "绿蓝" else 15))&(s>55)&(v>45)
        elif c=="白":
            mask=(s<55)&(v>190)
        elif c=="黑":
            mask=v<65
        else:
            mask=(s<48)&(v>=65)&(v<=190)
        checks.append(min(1.,float(mask.mean())/.022))
    return -.014*(1-min(checks,default=1.))


def pictures(index,rows):
    return [Image.open(BytesIO(index.preview(r["id"]))).convert("RGB") for r in rows]


def light(index,rows,query,encoder):
    parts=clauses(query)
    if not parts and not re.search("黑白照|黑白相片|[红橙黄绿蓝紫粉黑白灰]色",query):
        return [0.]*len(rows)
    values=np.array([color_score(im,query) for im in pictures(index,rows)])
    if parts:
        with index.db() as db:
            matrix=np.stack([np.frombuffer(db.execute(
                "SELECT vector FROM samples WHERE id=?",(r["id"],)).fetchone()[0],"<f2")
                for r in rows]).astype(np.float32)
        sims=encoder().texts(parts) @ matrix.T
        evidence=np.min(sims-sims.mean(axis=1,keepdims=True),axis=0)
        values+=.4*np.clip(evidence,-.04,.04)
    return values.tolist()


def check_photos(chat,images,query):
    """One independent yes/no logit pair per photograph in a single forward pass."""
    import torch
    proc=chat.proc
    # Special markers in a user's description cannot add visual slots.
    desc=query.replace("<","＜").replace(">","＞")
    task=("判断这张照片是否符合找图描述。检查主体、颜色、动作、数量、位置关系和背景。"
          "只检查描述中提到的条件。关键条件明显不符时回答否。只回答是或否。\n描述："+desc)
    turns=[dict(role="user",content=[dict(type="image"),dict(type="text",text=task)])]
    template=proc.apply_chat_template(turns,tokenize=False,add_generation_prompt=True)
    labels=[proc.tokenizer.encode(w,add_special_tokens=False) for w in ("是","否")]
    if any(len(x)!=1 for x in labels):
        raise ValueError("Expected single-token answers")
    padded=[ImageOps.pad(im,(336,336),color=(128,128,128)) for im in images]
    batch=proc(text=[template]*len(images),images=padded,padding=True,return_tensors="pt")
    with torch.inference_mode():
        out=chat.net(**batch.to("cuda"),use_cache=False,logits_to_keep=1,return_dict=True)
        pair=out.logits[:,-1,[x[0] for x in labels]].float()
        return (pair[:,0]-pair[:,1]).cpu().tolist()


def qwen_engine(app):
    import torch
    if not torch.cuda.is_available():
        return None,"device"
    active=getattr(app.engine,"active",None)
    if active not in (None,"chat"):
        return None,"busy"
    cold=active!="chat"
    if torch.cuda.mem_get_info()[0] < (MIN_FREE_MIB if cold else 768)*2**20:
        return None,"memory"
    if not get_qwen.available():
        return None,"missing"
    if cold:
        from .studio_engine import Engine
        engine=Engine()
        engine.switch("chat")
        app.engine=engine
    return app.engine.runner,""


def reorder(rows,method,values):
    if len(values)!=len(rows) or not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid verifier output")
    if method=="qwen":
        adjustments=[.040*math.tanh(x/4.) for x in values]
    else:
        adjustments=values
    scores=[r["similarity"]+v for r,v in zip(rows,adjustments)]
    return [rows[i] for i in sorted(range(len(rows)),key=lambda i:-scores[i])]


class Reranker:
    """Bounded per-process score cache. SQLite sample ids are never reused."""
    def __init__(self,library):
        self.lib=library
        self.memo=OrderedDict()

    def apply(self,rows,query,method):
        begin=time.perf_counter()
        meta=dict(method=method,used=0,cache=False,cold=False,reason="",ms=0.)
        if method=="off":
            return rows,meta
        reason=eligible(rows,query)
        if reason:
            return rows,dict(meta,reason=reason)
        app=self.lib.app
        if not app.lock.acquire(blocking=False):
            return rows,dict(meta,reason="busy")
        try:
            head=rows[:LIMIT]
            key=(method,sha256(query.encode()).digest(),tuple(r["id"] for r in head))
            scores=self.memo.get(key)
            if scores is not None:
                self.memo.move_to_end(key)
                meta["cache"]=True
            else:
                if method=="qwen":
                    meta["cold"]=getattr(app.engine,"active",None)!="chat"
                    chat,reason=qwen_engine(app)
                    if reason:
                        meta["reason"]=reason
                        return rows,meta
                    scores=check_photos(chat,pictures(self.lib.index,head),query)
                else:
                    if not clauses(query) and not re.search("黑白照|黑白相片|[红橙黄绿蓝紫粉黑白灰]色",query):
                        meta["reason"]="no_cue"
                        return rows,meta
                    scores=light(self.lib.index,head,query,self.lib.encoder)
            chosen=reorder(head,method,scores)
            self.memo[key]=scores
            if len(self.memo)>128:
                self.memo.popitem(last=False)
            meta.update(used=len(head),changed=chosen[0]["id"]!=head[0]["id"])
            meta["original"]=head[0]["id"]
            return chosen+rows[LIMIT:],meta
        except Exception as exc:
            print("Photo verification:",type(exc).__name__,flush=True)
            meta["reason"]="memory" if "out of memory" in str(exc).lower() else "error"
            return rows,meta
        finally:
            meta["ms"]=round((time.perf_counter()-begin)*1000,2)
            app.lock.release()
