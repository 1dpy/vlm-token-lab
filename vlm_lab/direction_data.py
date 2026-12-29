"""Local-only MVBench Moving Direction clips. Download only the referenced archive members."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile,crc32
from hashlib import sha256
import json
import re

from .get_moments import URL
from .get_video import get
from .gqa import Archive,fetch,member

ROOT=Path("data/directions")
OUT=Path("runs/directions")
PUBLIC=Path("examples/directions")
METADATA=ROOT/"moving_direction.json"
DIGEST="81379646d91fb078a8b38de897f40977eeeebd946ca1c6ef0f58e4bde9d21209"
SPLIT=40
COLOR=dict(gray="灰",red="红",blue="蓝",green="绿",brown="棕",purple="紫",cyan="青",yellow="黄")
SHAPE=dict(sphere="球",cube="立方体",cylinder="圆柱体")
ANSWERS=("The object is stationary.","Up and to the right.","Down and to the right.",
         "Down and to the left.","Up and to the left.")


def records():
    raw=METADATA.read_bytes()
    assert sha256(raw).hexdigest()==DIGEST
    data=json.loads(raw)
    ids=sorted(range(len(data)),key=lambda i:sha256(("direction-22/"+data[i]["video"]).encode()).digest())
    assert len({r["video"] for r in data})==len(data)==200
    rows=[]
    for j,i in enumerate(ids):
        item=data[i]
        video=item["video"]
        assert re.fullmatch(r"video_\d+\.mp4",video)
        color=next(COLOR[k] for k in COLOR if k in item["question"].lower().split())
        shape=next(SHAPE[k] for k in SHAPE if k in item["question"].lower())
        rows.append(dict(key=i,video=video,split="dev" if j<SPLIT else "test",
                         q=f"画面中的{color}色{shape}往哪个方向移动？如果没有移动就说静止。",
                         target=ANSWERS.index(item["answer"])))
    return rows


class Clips(Archive):
    def __init__(self):
        self.url=URL+"video/clevrer.zip"
        self.tail,self.size=fetch(self.url,"-65536")
        self.pos=0


def download():
    get((URL+"json/moving_direction.json",METADATA,DIGEST))
    rows=records()
    archive=Clips()
    with ZipFile(archive) as z:
        infos={Path(v.filename).name:v for v in z.infolist() if v.filename.endswith(".mp4")}
    def save(r):
        info=infos[r["video"]]
        path=ROOT/r["video"]
        blob=path.read_bytes() if path.is_file() else member(archive.url,info)
        if len(blob)!=info.file_size or crc32(blob)!=info.CRC:
            raise ValueError(path)
        if not path.is_file():
            path.write_bytes(blob)
    with ThreadPoolExecutor(4) as workers:
        for i,_ in enumerate(workers.map(save,rows),1):
            if i%10==0:
                print("verified",i,flush=True)


if __name__=="__main__":
    download()
