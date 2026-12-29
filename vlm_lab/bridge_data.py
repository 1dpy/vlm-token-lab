"""Local-only MVBench clips for the new video compression check."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, crc32
import json

from .get_moments import ROOT as OLD, URL
from .get_video import get
from .gqa import Archive, fetch, member

DATA = Path("data/bridge")
OUT = Path("runs/bridge")
PUBLIC = Path("examples/bridge")
TASKS = ("fine_grained_action", "object_interaction", "moving_attribute")
TOTAL = (200, 196, 183)
HASHES = {
    "fine_grained_action": "21fb61328ab02e399170a22a2a4080a05dff18e8423de709e49b9fa2180fde58",
    "object_interaction": "9624cf2fef5ad4ec882edf955ce1d10c806e71e4e8c6a880fd867b224914302b",
    "moving_attribute": "b760214e4320b2ceed4580cc0febfc8c8b084487c7efcaef712b704adb850548",
}
MOMENTS = DATA/"Moments_in_Time_Raw.zip"
MOMENTS_HASH = "16add0d03cbb7c6b76974551879f7dc8a7ce985b89699a2231136b81d3ba9967"


class Remote(Archive):
    def __init__(self, name):
        self.url = URL+"video/"+name+".zip"
        self.tail, self.size = fetch(self.url, "-65536")
        self.pos = 0


def items(task):
    # Exclude by underlying video name, even for a different subclip or question.
    from .direction_data import METADATA, DIGEST
    from .position_check import ROOT, FILE, HASH
    from .get_moments import FILES
    skip = []
    if task == TASKS[1]:
        skip = [(OLD/"action_localization.json", FILES["json/action_localization.json"])]
    elif task == TASKS[2]:
        skip = [(METADATA, DIGEST), (ROOT/FILE, HASH)]
    used = set()
    for path, expected in skip:
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(path)
        used.update(r["video"] for r in json.loads(raw))
    raw = (DATA/(task+".json")).read_bytes()
    if sha256(raw).hexdigest() != HASHES[task]:
        raise ValueError("Unexpected metadata")
    data = [(i,r) for i,r in enumerate(json.loads(raw)) if r["video"] not in used]
    if len(data) != len({r["video"] for i,r in data}) or len(data) != TOTAL[TASKS.index(task)]:
        raise ValueError("Unexpected source count")
    for i,r in data:
        n = len(r["candidates"])
        if n not in (2,3,4) or len(set(r["candidates"])) != n or r["answer"] not in r["candidates"]:
            raise ValueError((task,i))
    return data


def download():
    for task, signature in HASHES.items():
        name = task+".json"
        get((URL+"json/"+name, DATA/name, signature))
    get((URL+"video/"+MOMENTS.name, MOMENTS, MOMENTS_HASH))
    with ZipFile(MOMENTS) as z:
        for _, row in items(TASKS[0]):
            z.getinfo("Moments_in_Time_Raw/videos/"+row["video"])
    for task, archive in zip(TASKS[1:], ("star", "clevrer")):
        rows = items(task)
        folder = DATA/task
        folder.mkdir(exist_ok=True, parents=True)
        reader = Remote(archive)
        with ZipFile(reader) as z:
            infos = {Path(x.filename).name:x for x in z.infolist() if x.filename.endswith(".mp4")}

        def save(entry):
            _, r = entry
            name = r["video"]
            if Path(name).name != name:
                raise ValueError("Invalid video key")
            target, info = folder/name, infos[name]
            if target.exists():
                data = target.read_bytes()
            else:
                data = member(reader.url, info)
            if len(data) != info.file_size or crc32(data) != info.CRC:
                raise ValueError(name)
            if not target.exists():
                target.with_suffix(".part").write_bytes(data)
                target.with_suffix(".part").replace(target)
        with ThreadPoolExecutor(6) as pool:
            for j, _ in enumerate(pool.map(save, rows), 1):
                if j%16 == 0 or j == len(rows):
                    print(task, j, flush=True)


if __name__ == "__main__":
    download()
