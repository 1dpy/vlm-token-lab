"""Deterministic eight-frame input cache, shared by every inference path."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import argparse
import time

import av
import numpy as np
from PIL import Image

from .change_data import OUT, sources


def sample(raw,accelerate=False):
    from av.codec.hwaccel import HWAccel
    hw = HWAccel("cuda",allow_software_fallback=False) if accelerate else None
    with av.open(BytesIO(raw),hwaccel=hw) as stream:
        v = stream.streams.video[0]
        if not accelerate:
            v.thread_count = 2
        length = v.frames
        if length<8 or not v.average_rate:
            raise ValueError("Missing frame count")
        wanted = set(np.linspace(0,length-1,8).round().astype(int))
        factor = min(1.,448/max(v.width,v.height))
        w,h = [max(2,round(dim*factor/2)*2) for dim in (v.width,v.height)]
        images,times = [],[]
        for i,f in enumerate(stream.decode(v)):
            if i in wanted:
                if f.format.name=="nv12":
                    f = f.reformat(format="yuv420p")
                images.append(f.reformat(width=w,height=h,format="rgb24",interpolation="AREA").to_ndarray())
                times.append(f.time)
        if i+1!=length or len(images)!=8 or np.any(np.diff(times)<=0):
            raise ValueError("Inconsistent video clock")
        return np.stack(images),np.array(times)-times[0]


def prepare(job):
    path,key,folder = job
    dest = folder/(key+".npz")
    if dest.exists():
        return
    for _ in range(300):
        if path.is_file():
            break
        time.sleep(2)
    raw = path.read_bytes()
    frames,times = sample(raw,folder.name=="new")
    tmp = dest.with_suffix(".part.npz")
    np.savez(tmp,frames=frames,times=times,sha=sha256(raw).hexdigest())
    tmp.replace(dest)


def read(path):
    with np.load(path,allow_pickle=False) as f:
        x = f["frames"]
        digest = sha256(x.tobytes()).hexdigest()
        return [Image.fromarray(v) for v in x],f["times"].tolist(),str(f["sha"]),digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev",action="store_true")
    dev = parser.parse_args().dev
    folder = OUT/("old" if dev else "new")
    folder.mkdir(exist_ok=True,parents=True)
    if dev:
        from .state_data import rows
        jobs = [(p,str(i),folder) for i,p,r in rows()]
    else:
        jobs = [(p,key,folder) for _,key,p,_ in sources()]
    with ThreadPoolExecutor(5 if dev else 2) as pool:
        for n,_ in enumerate(pool.map(prepare,jobs),1):
            if n%10==0 or n==len(jobs):
                print(n,"/",len(jobs),flush=True)


if __name__=="__main__":
    main()
