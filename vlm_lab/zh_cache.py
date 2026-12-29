"""Local-only lossless cache of the studio's adaptive video inputs."""
from pathlib import Path
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor
import hashlib

import numpy as np
from PIL import Image

from .zh_cases import tasks
from .studio_io import SAMPLES,decode_video

OUT=Path("runs/zh")
CACHE=OUT/"frames"


def build(r):
    path=CACHE/(r["source"]+".npz")
    if path.is_file():
        return
    with ZipFile(SAMPLES["video"][0]) as z:
        data=z.read("videos/"+r["source"]+".mp4")
    frames,times,meta=decode_video(data,sampling="adaptive")
    tmp=path.with_suffix(".tmp.npz")
    np.savez(tmp,images=np.stack([np.asarray(im) for im in frames]),times=times,
             indices=meta["indices"],sha=hashlib.sha256(data).hexdigest())
    tmp.replace(path)


def fetch(r):
    path=CACHE/(r["source"]+".npz")
    with np.load(path,allow_pickle=False) as f:
        return [Image.fromarray(im) for im in f["images"]],f["times"].tolist(),f["indices"].tolist(),str(f["sha"])


def main():
    import sys
    CACHE.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(3) as pool:
        for j,_ in enumerate(pool.map(build,sorted(tasks("--check" in sys.argv),key=lambda r:r["split"])),1):
            if j%5==0:
                print("clips",j,flush=True)


if __name__=="__main__":
    main()
