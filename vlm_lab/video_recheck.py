"""Supplementary checks. Keep the originally scheduled trial intact."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .paired_media import video_split
from .video_results import read, summarize, require, COMPARISONS
from .video_study import design as configuration, timing, verify_assets, VideoRunner, SPEED


def exact_swap(values):
    """Two-sided, source-level paired permutation of the signed count differences."""
    counts = Counter({0:1})
    for value in values:
        if value:
            other = Counter()
            for total, n in counts.items():
                other[total + value] += n
                other[total - value] += n
            counts = other
    threshold = abs(sum(values))
    return sum(n for k,n in counts.items() if abs(k) >= threshold) / sum(counts.values())


def compare(pairs):
    checks = {}
    for a,b in COMPARISONS:
        delta = [sum(int(r["modes"][a]["correct"]) - int(r["modes"][b]["correct"])
                     for r in p["rows"]) for p in pairs]
        checks[a+"-"+b] = dict(improved=sum(x > 0 for x in delta), degraded=sum(x < 0 for x in delta),
                               p=round(exact_swap(delta), 7))
    return checks


def stability(design, pairs, original, repeat):
    keys = ("source", "index", "trial", "mode", "k")
    require(all(all(x[k] == y[k] for k in keys) for x,y in zip(original,repeat, strict=True)),
            "Different timing schedule")
    stats = summarize(design, pairs, repeat)
    methods = {}
    for mode in SPEED:
        cur = [x for x in repeat if x["mode"] == mode]
        full = [x for x in repeat if x["mode"] == "full"]
        methods[mode] = dict(**stats["methods"][mode]["time"],
                             paired_ratio=round(float(np.median([a["ms"]/b["ms"] for a,b in zip(cur,full)])),5))
    return dict(times=methods, permutations=compare(pairs))


def execute(archive,dest):
    manifest, pairs, original = read(archive)
    dev,test = video_split()
    require(configuration("test",test,dev,verify_assets()) == manifest, "Use the frozen test environment")
    if (dest/"timing.json").exists():
        raise FileExistsError("Use a new output directory for each timing run")
    dest.mkdir(parents=True, exist_ok=True)
    runner = VideoRunner()
    timing(runner, test, dest)
    repeat = json.loads((dest/"timing.json").read_text())
    info = stability(manifest,pairs,original,repeat)
    (dest/"summary.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf8")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("examples/video-test"))
    parser.add_argument("--out", type=Path, default=Path("runs/video-recheck"))
    args = parser.parse_args()
    execute(args.archive, args.out)
