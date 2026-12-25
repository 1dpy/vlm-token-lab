"""Fetch just the required members of the Stanford GQA archives (CRC checked)."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from itertools import combinations
import hashlib
import io
import json
import random
from pathlib import Path
import time
import zipfile

import requests
from PIL import Image

ROOT = Path("data/gqa")
BASE = "https://downloads.cs.stanford.edu/nlp/data/gqa/"


def fetch(url, interval):
    for attempt in range(5):
        try:
            r = requests.get(url, headers={"Range": "bytes=" + interval}, stream=True, timeout=(15, 90))
            with r:
                if r.status_code != 206:
                    raise IOError(f"HTTP {r.status_code} range unavailable")
                bounds, total = r.headers["Content-Range"].split("/")
                left, right = map(int, bounds.split()[1].split("-"))
                content = r.content
                if len(content) != right - left + 1 or (not interval.startswith("-") and interval != f"{left}-{right}"):
                    raise IOError("Partial archive member")
                return content, int(total)
        except (requests.RequestException, OSError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


class Archive(io.RawIOBase):
    def __init__(self, name):
        self.url = BASE + name
        self.tail, self.size = fetch(self.url, "-65536")
        self.pos = 0

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    def read(self, n=-1):
        start = self.pos
        end = self.size if n < 0 else min(start + n, self.size)
        if end <= start:
            return b""
        self.pos = end
        if start >= self.size - len(self.tail):
            return self.tail[start - self.size:][:end - start]
        return fetch(self.url, f"{start}-{end - 1}")[0]


def member(url, info):
    # Fetch a local header and compressed payload together. Let zipfile check CRC.
    import copy
    local = copy.copy(info)
    first = local.header_offset
    last = min(local._end_offset, first + 4096 + local.compress_size) - 1
    buf, _ = fetch(url, f"{first}-{last}")
    local.header_offset = 0
    local._end_offset -= first
    with zipfile.ZipFile(io.BytesIO(), "w") as reader:
        reader.fp = io.BytesIO(buf)
        return reader.read(local)


def metadata(archive, name):
    dest = ROOT / name
    if not dest.exists():
        source = Archive(archive)
        with zipfile.ZipFile(source) as z:
            info = next(f for f in z.infolist() if f.filename.split("/")[-1] == name)
            data = member(source.url, info)
        dest.write_bytes(data)
    print(name, hashlib.sha256(dest.read_bytes()).hexdigest(), flush=True)
    return json.loads(dest.read_bytes())


def make_pairs(questions, graphs, count=152):
    groups = defaultdict(list)
    for qid, q in sorted(questions.items()):
        image_id = q["imageId"]
        refs = set(q["annotations"]["question"].values())
        if len(refs) != 1 or image_id not in graphs:
            continue
        scene = graphs[image_id]
        obj = scene["objects"].get(next(iter(refs)))
        if obj and obj["w"] > 0 and obj["h"] > 0:
            box = [(obj[k] / scene[axis]) for k, axis in zip(("x","y","w","h"), ("width","height")*2)]
            groups[image_id].append(dict(qid=qid, question=q["question"], answer=q["answer"],
                                         kind=q["types"]["structural"], box=box))
    rng = random.Random(20261225)
    pool = []
    for image_id, records in sorted(groups.items()):
        choices = []
        for a, b in combinations(records, 2):
            x, y, w, h = a["box"]
            u, v, s, t = b["box"]
            if (x+w <= u or u+s <= x or y+h <= v or v+t <= y):
                choices.append([a, b])
        if choices:
            pool.append(dict(image=image_id, items=rng.choice(choices)))
    print(len(pool), "eligible images", flush=True)
    return rng.sample(pool, count)


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    questions = metadata("questions1.2.zip", "val_balanced_questions.json")
    graphs = metadata("sceneGraphs.zip", "val_sceneGraphs.json")
    pairs = make_pairs(questions, graphs)
    del questions, graphs
    for i, p in enumerate(pairs):
        p["split"] = "dev" if i < 24 else "test"
    source = Archive("images.zip")
    with zipfile.ZipFile(source) as z:
        lookup = {Path(f.filename).stem: f for f in z.infolist() if f.filename.endswith(".jpg")}

    def save(p):
        info = lookup[p["image"]]
        path = ROOT / Path(info.filename).name
        if not path.exists():
            data = member(source.url, info)
            Image.open(io.BytesIO(data)).verify()
            path.write_bytes(data)
        if zipfile.crc32(path.read_bytes()) != info.CRC:
            raise ValueError(f"CRC mismatch {path}")
        p["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    def attempt(p):
        try:
            save(p)
        except (OSError, requests.RequestException) as exc:
            print(p["image"], type(exc).__name__, flush=True)

    for retry in range(4):
        remaining = [p for p in pairs if "sha256" not in p]
        if not remaining:
            break
        print(len(remaining), "left", flush=True)
        with ThreadPoolExecutor(3) as pool:
            for i, _ in enumerate(pool.map(attempt, remaining)):
                if i % 10 == 0:
                    print(i+1, "images", flush=True)
        ready = [p for p in pairs if "sha256" in p]
        (ROOT / "ready.json").write_text(json.dumps(ready, indent=2), encoding="utf8")
    if len(ready) != len(pairs):
        raise IOError("Retry to finish the fixed sample")
    (ROOT / "pairs.json").write_text(json.dumps(pairs, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
