"""Previously unused MVBench State Change clips. Skip every source used in another experiment."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, crc32

from .bridge_data import Remote,URL,member,get

ROOT = Path("data/ensemble")
FILE = ROOT/"state_change.json"
DIGEST = "21fa00a1e4fdbd3a0fda4d04f1b4dfd8ee62a1e3f3663fdb0f6e40799c36027f"
OUT = Path("runs/semantic/state")
PUBLIC = Path("examples/semantic/state")


def rows():
    data = FILE.read_bytes()
    if sha256(data).hexdigest()!=DIGEST:
        raise ValueError("Unexpected metadata")
    clips = json.loads(data)
    assert len(clips)==len({r["video"] for r in clips})==200
    for i,r in enumerate(clips):
        if Path(r["video"]).name!=r["video"] or len(set(r["candidates"]))!=3:
            raise ValueError(i)
        yield i,ROOT/"state_change"/r["video"],r


def main():
    get((URL+"json/state_change.json",FILE,DIGEST))
    (ROOT/"state_change").mkdir(exist_ok=True)
    source = Remote("perception")
    with ZipFile(source) as z:
        infos = {Path(v.filename).name:v for v in z.infolist() if v.filename.endswith(".mp4")}

    def download(row):
        _,path,_ = row
        info = infos[path.name]
        raw = path.read_bytes() if path.exists() else member(source.url,info)
        if len(raw)!=info.file_size or crc32(raw)!=info.CRC:
            raise ValueError("Corrupt media")
        if not path.exists():
            path.with_suffix(".part").write_bytes(raw)
            path.with_suffix(".part").replace(path)
    with ThreadPoolExecutor(5) as pool:
        for i,_ in enumerate(pool.map(download,rows()),1):
            if i%10==0:
                print("verified",i,flush=True)


if __name__=="__main__":
    main()
