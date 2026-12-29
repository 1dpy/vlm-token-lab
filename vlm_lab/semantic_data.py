"""Four untouched MVBench tasks. Keep source grouping independent of answer labels."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, crc32

from .bridge_data import Remote, URL, get, member, HASHES
from .get_moments import FILES

ROOT = Path("data/ensemble")
PUBLIC = Path("examples/semantic")
OUT = Path("runs/semantic")
METADATA = {
    "action_localization": FILES["json/action_localization.json"],
    "object_interaction": HASHES["object_interaction"],
    "action_sequence": "d5f8c063a5ae5a433c3fb8ff78a03acbf0513a01928b384ed90a1e044adf230e",
    "action_prediction": "15601d39ca8604dbb642149c097f416518f4816b0c0bec57a6202d95f8bdac79",
    "unexpected_action": "76b6f440ccb1ed007c67236c0ec7a39ee7cfbfb04197e9cc4a303b9230ca958b",
    "scene_transition": "edab8a7992851061cac170f7e50782961ec21826f99e70ee72ae73a9dafb79f9",
}
ARCHIVES = {"action_sequence":"star", "action_prediction":"star",
            "unexpected_action":"FunQA_test", "scene_transition":"scene_qa"}
# Missing from the distributor's star.zip. Indices in pinned metadata, zero-based.
MISSING = (92,107,114,125,129,140,143,168,176,178,181,188)
SIZES = (103,112,127,200)


def rows():
    used = set()
    counts = []
    for task, digest in METADATA.items():
        raw = (ROOT/(task+".json")).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(task)
        n = 0
        for i, r in enumerate(json.loads(raw)):
            name = Path(r["video"]).name
            source = name.rsplit("_",2)[0] if task=="unexpected_action" else name
            if source in used:
                continue
            used.add(source)
            if task not in ARCHIVES or (task=="action_sequence" and i in MISSING):
                continue
            group = name.split("_")[0] if task=="scene_transition" else source
            key = sha256((ARCHIVES[task]+"/"+group).encode()).hexdigest()
            if len(r["candidates"])!=4 or len(set(r["candidates"]))!=4:
                raise ValueError((task,i))
            yield task,i,key,ROOT/task/name,r
            n += 1
        if task in ARCHIVES:
            counts.append(n)
    if tuple(counts)!=SIZES:
        raise ValueError(counts)


def download():
    for t,digest in METADATA.items():
        name = t+".json"
        get((URL+"json/"+name,ROOT/name,digest))
    clips = list(rows())
    for archive in dict.fromkeys(ARCHIVES.values()):
        reader = Remote(archive)
        with ZipFile(reader) as z:
            infos = {Path(x.filename).name:x for x in z.infolist() if x.filename.endswith(".mp4")}
        paths = [path for t,_,_,path,_ in clips if ARCHIVES[t]==archive]

        def save(target):
            target.parent.mkdir(exist_ok=True, parents=True)
            info = infos[target.name]
            data = target.read_bytes() if target.exists() else member(reader.url,info)
            if len(data)!=info.file_size or crc32(data)!=info.CRC:
                raise ValueError(target)
            if not target.exists():
                target.with_suffix(".part").write_bytes(data)
                target.with_suffix(".part").replace(target)

        with ThreadPoolExecutor(5) as pool:
            for j,_ in enumerate(pool.map(save, paths),1):
                if j%25==0 or j==len(paths):
                    print(archive,j,len(paths),flush=True)


if __name__=="__main__":
    download()
