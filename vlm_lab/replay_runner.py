"""Opt-in, single-request CUDA graphs. No model, prompt or media results cached."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from PIL import ImageOps
import torch

from .media import VideoRunner
from .replay_kernels import Graph,language,probe_logits,vision


def bucket(length,depth):
    if depth in (5,30) and 640<=length<=768:
        return 768
    if depth==30 and 321<=length<=448:
        return next(k for k in (340,384,448) if k>=length)
    return None


def pad_right(x,size):
    if size<x.shape[1]:
        raise ValueError("Refusing to truncate a real token")
    return torch.nn.functional.pad(x,(0,0,0,size-x.shape[1]))


def normalize_frame(im):
    rgb=im if im.mode=="RGB" else im.convert("RGB")
    return np.asarray(ImageOps.pad(rgb,(512,512),color=(128,128,128)))


def compatible():
    import transformers
    return (torch.cuda.is_available() and torch.cuda.get_device_name()=="NVIDIA GeForce RTX 4060 Laptop GPU"
            and str(torch.__version__)=="2.8.0+cu128" and transformers.__version__=="4.56.2")


class ReplayRunner(VideoRunner):
    """Borrow a loaded VideoRunner. Each instance belongs to a single locked session."""
    def __init__(self,original):
        if not compatible() or original.device!="cuda" or original.net.dtype!=torch.float16:
            raise ValueError("Unverified graph configuration")
        self.original=original
        for name in ("net","proc","tok","image_id","device"):
            setattr(self,name,getattr(original,name))
        self.workers=ThreadPoolExecutor(max_workers=4,thread_name_prefix="frame")
        self.graphs={}
        self.vision_only=False
        self.fallbacks=[]
        self.build_ms=0.

    def close(self):
        self.workers.shutdown(wait=True)
        self.graphs.clear()

    def replay(self,key,fn,x):
        if key not in self.graphs:
            torch.cuda.synchronize()
            t=perf_counter()
            self.graphs[key]=Graph(fn,x)
            torch.cuda.synchronize()
            self.build_ms+=(perf_counter()-t)*1000
        return self.graphs[key](x)

    def encode(self,images):
        if len(images)!=8:
            return self.original.encode(images)
        frames=np.stack(list(self.workers.map(normalize_frame,images)))
        x=torch.as_tensor(frames,device=self.device).permute(0,3,1,2).float()/127.5-1.
        pixels=x.to(self.net.dtype).unsqueeze(0)
        v=self.replay("vision",lambda inp:vision(self.net,inp),pixels)
        return v,pixels

    def hidden(self,ids,v,depth,size):
        cols=ids==self.image_id
        x=self.net.model.text_model.embed_tokens(ids[None])
        x[0,cols]=v
        y=self.replay((depth,size),lambda z:language(self.net,z,depth),pad_right(x,size))
        return y[:,:len(ids)],cols

    def score(self,ids,span,visual):
        size=bucket(len(ids),5)
        if self.vision_only or size is None:
            if not self.vision_only:
                self.fallbacks.append(["probe",len(ids)])
            return self.original.score(ids,span,visual)
        real,cols=self.hidden(ids,visual,5,size)
        return probe_logits(self.net,real,cols,span).cpu().numpy()

    def predict(self,args,choices):
        ids=args["input_ids"][0]
        size=bucket(len(ids),30)
        if not choices or self.vision_only or size is None:
            if choices and not self.vision_only:
                self.fallbacks.append(["answer",len(ids)])
            return self.original.predict(args,choices)
        codes=[self.tok.encode(" "+label,add_special_tokens=False) for label in choices]
        if not all(len(xs)==1 for xs in codes):
            raise ValueError("One token required for each letter")
        h,_=self.hidden(ids,args["image_hidden_states"][0],30,size)
        # Match the eager RMSNorm reduction on every real position before slicing.
        end=self.net.model.text_model.norm(h)[:,-1:]
        logits=self.net.lm_head(end)[0,0,[x[0] for x in codes]].float()
        return choices[int(logits.argmax())],logits.tolist()
