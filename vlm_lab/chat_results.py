"""Paired, cluster-aware analysis. Reads numeric records without loading any weights."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from .grounding import iou

EX = Path("examples/chat")
MODES = ("fixed8", "matched", "adaptive")
DIMS = ("action", "direction", "order", "speed", "attribute_change")


def read_records(folder):
    videos = [json.loads(line) for line in (folder/"frame-study.jsonl").read_bytes().splitlines()]
    photos = json.loads((folder/"grounding-study.json").read_bytes())
    return videos, photos


def paired(groups):
    """Rows are independent clusters. Weight every sampled question equally."""
    rng = np.random.default_rng(20261228)
    parts = np.array([[len(g), sum(a and not b for a,b in g),
                       sum(b and not a for a,b in g)] for g in groups], dtype=np.int64)
    draws = rng.integers(len(groups), size=(10000, len(groups)))
    n, plus, minus = parts.sum(axis=0)
    total, win, loss = parts[draws].sum(axis=1).T
    interval = np.percentile(100*(win-loss)/total, [2.5, 97.5])
    return dict(gain=int(plus), loss=int(minus), pp=round(float(100*(plus-minus)/n), 3),
                ci=np.round(interval, 3).tolist())


def video_summary(clips):
    pilot = json.loads((EX/"chat-answers.json").read_bytes())
    exclude = {n for row in pilot for n in re.findall(r"\d+", row["video"])}
    assert len(clips) == len({v["video"] for v in clips}) == 182
    rows = [row for v in clips for row in v["rows"]]
    assert len(rows) == len({r["row"] for r in rows}) == 818
    assert {r["dim"] for r in rows} == set(DIMS)
    for clip in clips:
        assert clip["video"].isdecimal() and clip["video"] not in exclude
        indices = clip["indices"]
        assert indices == sorted(set(indices)) and indices[0] == 0 and indices[-1] == clip["total"]-1
        assert len(indices) in range(4, 17, 2)
        assert clip["tokens"]["adaptive"] == clip["tokens"]["matched"]
        assert all(0 < clip["tokens"][m] <= 1320 for m in MODES)
        if len(indices) == 8:
            assert clip["tokens"]["fixed8"] == clip["tokens"]["matched"]
            assert all(r["fixed8"] == r["matched"] for r in clip["rows"])
        assert clip["rows"]
        for r in clip["rows"]:
            assert r["correct"] in list("ABCD")
            assert all(r[m] in [None, *"ABCD"] for m in MODES)
    def scores(group):
        return dict(n=len(group), **{m: sum(r[m] == r["correct"] for r in group) for m in MODES})
    comparison = {}
    for m in ("fixed8", "matched"):
        comparison[m] = paired([[(r["adaptive"] == r["correct"], r[m] == r["correct"])
                                 for r in v["rows"]] for v in clips])
    return dict(clips=len(clips), overall=scores(rows), paired=comparison,
                invalid={m: sum(r[m] is None for r in rows) for m in MODES},
                by_type={k: scores([r for r in rows if r["dim"] == k]) for k in DIMS},
                tokens={m: sum(v["tokens"][m] for v in clips) for m in MODES},
                frames=sum(len(v["indices"]) for v in clips),
                histogram=dict(sorted(Counter(str(len(v["indices"])) for v in clips).items(),
                                      key=lambda r: int(r[0]))))


def overlap(row):
    old = row["qwen"]
    new = row["candidates"][0]["box"] if row["candidates"] else old
    return tuple(iou(box, row["reference"]) if box else 0. for box in (old, new))


def photo_summary(records):
    prompts = json.loads((EX/"grounding-queries.json").read_bytes())
    pilot = json.loads((EX/"chat-location.json").read_bytes())
    dev = [r for r in records if r["split"] == "dev"]
    test = [r for r in records if r["split"] == "test"]
    assert len(dev) == 10 and len(test) == 128 and len(records) == 138
    assert len({r["image"] for r in test}) == len(test)
    assert not ({r["image"] for r in test} & {r["image"] for r in dev})
    assert [r["qid"] for r in test] == list(prompts)
    assert all(r["query"] == prompts[r["qid"]] + "在哪里？" for r in test)
    for before, row in zip(pilot, dev, strict=True):
        assert all(before[k] == row[k] for k in ("qid", "query"))
        assert before["box"] == row["qwen"] and abs(overlap(row)[0]-before["iou"]) <= .00001
    for row in records:
        for box in [row["qwen"], *(d["box"] for d in row["candidates"])]:
            if box is not None:
                x, y, u, v = box
                assert 0 <= x < u <= 1 and 0 <= y < v <= 1
        assert all(d["detector"] == "grounding-dino-tiny" and .20 <= d["score"] <= 1
                   for d in row["candidates"])
    def one(group):
        values = [overlap(r) for r in group]
        def stat(v):
            return dict(hit50=sum(x >= .5 for x in v), hit75=sum(x >= .75 for x in v),
                        mean=round(sum(v)/len(v), 5))
        ret = dict(n=len(group), qwen=stat([a for a,b in values]), updated=stat([b for a,b in values]),
                   fallback=sum(not r["candidates"] for r in group))
        if group is test:
            ret["paired"] = paired([[(b >= .5, a >= .5)] for a,b in values])
        return ret
    return dict(dev=one(dev), test=one(test),
                single=one([r for r in test if r["same_category"] == 1]),
                repeated=one([r for r in test if r["same_category"] > 1]))


def validate_sources(videos, photos):
    from .frame_study import cases
    from .grounding_study import samples
    groups = cases()
    assert [v["video"] for v in videos] == list(groups)
    for clip in videos:
        for r, (idx, row) in zip(clip["rows"], groups[clip["video"]], strict=True):
            assert (r["row"], r["dim"], r["correct"]) == (idx, row["dim"], row["answer"][0])
    for r, original in zip(photos, samples(), strict=True):
        assert all(r[k] == v for k, v in original.items())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", action="store_true", help="read runs/ and write a new summary there")
    parser.add_argument("--sources", action="store_true", help="also check real dataset keys and labels")
    args = parser.parse_args()
    folder = Path("runs") if args.runs else EX
    videos, photos = read_records(folder)
    if args.sources:
        validate_sources(videos, photos)
    result = dict(video=video_summary(videos), location=photo_summary(photos))
    text = json.dumps(result, ensure_ascii=False, indent=2)
    path = folder/"study-summary.json"
    if args.runs:
        path.write_text(text+"\n", encoding="utf8")
    else:
        assert json.loads(path.read_bytes()) == result
    print(text)


if __name__ == "__main__":
    main()
