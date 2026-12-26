"""Frozen split and media integrity checks for experiment 12."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from .get_video import DATA
from .paired_media import video_split

PHASES={"dev":(12,24),"fresh":(120,500),"revisit":(72,144)}
ROOT=Path("examples/temporal")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def fingerprint(path):
    return sha(path.read_bytes().replace(b"\r\n",b"\n"))


def sources(phase):
    dev,old=video_split()
    if phase in ("dev","revisit"):
        data=[]
        for pair in dev if phase=="dev" else old:
            name=pair["source"]
            items=[dict(video=name+ext,question=pair["question"],dim=pair["dim"],
                        choices=pair["choices"],label=pair["labels"][j])
                   for j,ext in enumerate(("","_reverse"))]
            data.append(dict(source=name,items=items))
    elif phase=="fresh":
        import pyarrow.parquet as pq
        used={p["source"] for p in dev+old}
        if len(used)!=84:
            raise ValueError("Unexpected prior split")
        by_source=defaultdict(list)
        for q in pq.read_table(DATA/"test-00000-of-00001.parquet").to_pylist():
            name,text=q["video_id"],q["question"]
            if not name.isdecimal() or name in used:
                continue
            letters="".join(re.findall(r"^([A-Z])\. ",text,re.M))
            if letters not in ("AB","ABC","ABCD") or q["answer"] not in text or q["answer"][0] not in letters:
                raise ValueError("Invalid multiple-choice row")
            by_source[name].append(dict(video=name,question=text,choices=letters,
                                        dim=q["dim"],label=q["answer"][0]))
        data=[dict(source=name,items=sorted(rows,key=lambda q:(q["dim"],q["question"])))
              for name,rows in sorted(by_source.items())]
    else:
        raise ValueError(phase)
    if (len(data),sum(len(p["items"]) for p in data))!=PHASES[phase]:
        raise ValueError("Unexpected sample count")
    return data


@lru_cache(maxsize=1)
def checksums():
    names={q["video"] for phase in PHASES for p in sources(phase) for q in p["items"]}
    with ZipFile(DATA/"tempcompass_videos.zip") as z:
        media={n:sha(z.read(f"videos/{n}.mp4")) for n in sorted(names)}
    old={v for n,v in media.items() if n.endswith("_reverse")}
    new={media[p["source"]] for p in sources("fresh")}
    prior={media[p["source"]] for phase in ("dev","revisit") for p in sources(phase)}
    if (old|prior)&new or len(new)!=120:
        raise ValueError("Identical media across or within cohorts")
    return media


def manifest(data):
    ids=checksums()
    return [dict(source=p["source"],items=[dict(video=q["video"],sha256=ids[q["video"]],
                 dim=q["dim"],choices=q["choices"],question=sha(q["question"].encode()))
            for q in p["items"]]) for p in data]


def prior(phase):
    import gzip
    if phase=="fresh":
        return None
    path=Path("examples")/("video-dev" if phase=="dev" else "video-test")/"records.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()))
