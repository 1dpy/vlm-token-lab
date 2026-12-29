"""Perception Test valid. Lock a source-disjoint sample before scoring, no answer filter."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,crc32
import json
import re

from .gqa import Archive,fetch,member
from .get_video import get
from .state_data import DIGEST,FILE
from .bridge_data import URL

ROOT = Path("data/changes")
OUT = Path("runs/changes")
PUBLIC = Path("examples/changes")
BASE = "https://storage.googleapis.com/dm-perception-test/"
META = {"zip_data/valid_annotations.zip":"eeefeb43955b1850b5e521ad774fe66675baac0a2a06617bd83ffbe43aaf03d7",
        "misc/cut_frame_mapping_valid.json":"3cd9ae2d56f28ba70fa80ccca04aca6481ebab1bf1099f3aabe92afad89a67f7"}
STATES = ("lighting device","electric device","water","bag")
OTHER = ("change detection","task completion","action recognition","place recognition")
GROUPS = STATES+OTHER
SIZE = 32


class Videos(Archive):
    def __init__(self):
        self.url = BASE+"zip_data/valid_videos.zip"
        self.tail,self.size = fetch(self.url,"-65536")
        self.pos = 0


def metadata():
    for path,h in META.items():
        get((BASE+path,ROOT/Path(path).name,h))
    get((URL+"json/state_change.json",FILE,DIGEST))
    cut = json.loads((ROOT/"cut_frame_mapping_valid.json").read_bytes())
    used = {Path(r["video"]).stem for r in json.loads(FILE.read_bytes())}
    with ZipFile(ROOT/"valid_annotations.zip") as z:
        raw = z.read("all_valid.json")
    # Read only QA fields. Object boxes, action times and tracking labels are excluded.
    parts = re.split(rb'"(video_\d+)": \{"metadata": ',raw)
    decoder = json.JSONDecoder()
    pool = {}
    for name,part in zip(parts[1::2],parts[2::2]):
        key = name.decode()
        if cut.get(key)!=-1 or key in used:
            continue
        if b'"mc_question": ' in part:
            items = decoder.raw_decode(part.split(b'"mc_question": ',1)[1].decode())[0]
            pool[key] = items
    if len(pool)!=5338 or len(used)!=200:
        raise ValueError("Unexpected validation pool")
    return pool


def sources():
    pool = metadata()
    used = set()
    for group in GROUPS:
        choices = {}
        for name,items in pool.items():
            if name in used:
                continue
            states = [r for r in items if "state recognition" in r["tag"]]
            if group in STATES:
                questions = [r for r in states if group in r["question"]]
            elif not states:
                questions = [r for r in items if group in r["tag"]][:1]
            else:
                continue
            if questions:
                choices[name] = questions
        order = sorted(choices,key=lambda s:sha256(("r26/"+s).encode()).digest())
        if len(order)<SIZE:
            raise ValueError(group)
        for key in order[:SIZE]:
            used.add(key)
            qs = choices[key]
            if any(len(set(q["options"]))!=3 for q in qs):
                raise ValueError("Ambiguous options")
            yield group,key,ROOT/"clips"/(key+".mp4"),qs


def download():
    entries = list(sources())
    print(len(entries),sum(len(q) for *_,q in entries),"clips/questions",flush=True)
    reader = Videos()
    with ZipFile(reader) as z:
        infos = {p.filename:p for p in z.infolist()}
    (ROOT/"clips").mkdir(parents=True,exist_ok=True)
    print(sum(infos["videos/"+p.name].compress_size for _,_,p,_ in entries),"bytes",flush=True)

    def save(item):
        _,_,p,_ = item
        info = infos["videos/"+p.name]
        raw = p.read_bytes() if p.exists() else member(reader.url,info)
        if len(raw)!=info.file_size or crc32(raw)!=info.CRC:
            raise ValueError("Corrupt video")
        if not p.exists():
            p.with_suffix(".part").write_bytes(raw)
            p.with_suffix(".part").replace(p)
    with ThreadPoolExecutor(5) as pool:
        for n,_ in enumerate(pool.map(save,entries),1):
            if n%16==0:
                print(n,flush=True)


if __name__=="__main__":
    download()
