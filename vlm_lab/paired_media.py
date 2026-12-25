"""Development-only pairing and small real-data ablation, never used to tune test scores."""
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import re

from .get_video import DATA


def video_split():
    import pyarrow.parquet as pq
    data = pq.read_table(DATA/"test-00000-of-00001.parquet").to_pylist()
    # Keep identical wording and answer order so the video is the only change.
    lookup = {(q["video_id"], q["question"], q["dim"]):q for q in data}
    pairs = defaultdict(list)
    for a in data:
        name, question = a["video_id"], a["question"]
        if not name.isdecimal():
            continue
        b = lookup.get((name+"_reverse", question, a["dim"]))
        if not b or b["answer"][0] == a["answer"][0]:
            continue
        choices = "".join(re.findall(r"^([A-Z])\. ", question, re.M))
        if (len(choices) < 2 or a["answer"][0] not in choices or b["answer"][0] not in choices
                or a["answer"] not in question or b["answer"] not in question):
            continue
        pairs[name].append(dict(source=name, dim=a["dim"], question=question, choices=choices,
                                labels=[a["answer"][0], b["answer"][0]]))
    def order(s):
        return hashlib.sha256(("lab-v1/"+s).encode()).hexdigest()
    items = [min(pairs[k], key=lambda x:order(x["question"])) for k in sorted(pairs, key=order)]
    return items[:12], items[12:]


def examples(limit):
    from PIL import Image
    from .media import frames_for
    from .gqa import ROOT
    dev, held = video_split()
    print(len(dev), "development sources,", len(held), "held out", flush=True)
    for pair in dev[:limit]:
        for sign in (0, 1):
            name = pair["source"] + ("_reverse" if sign else "")
            frames, times = frames_for(name)
            question = pair["question"]+"\nAnswer with the letter only."
            yield ("video", pair["source"], sign, name, frames, times, question, pair["choices"], pair["labels"][sign])
    images = [p for p in json.loads((ROOT/"pairs.json").read_text()) if p["split"] == "dev"]
    for p in images[:limit]:
        picture = Image.open(ROOT/(p["image"]+".jpg")).convert("RGB")
        for j, q in enumerate(p["items"]):
            yield ("image", p["image"], j, q["qid"], [picture], [0.0],
                   q["question"]+" Answer with one word.", "", q["answer"])


def report(records):
    out = {}
    for media in ("image", "video"):
        rows = [r for r in records if r["media"] == media]
        if not rows:
            continue
        n = len(rows)
        assert n%2 == 0
        modes = {}
        for m in rows[0]["results"]:
            predictions = [r["results"][m] for r in rows]
            correct = [p["correct"] for p in predictions]
            modes[m] = dict(correct=sum(correct), both=sum(a and b for a,b in zip(correct[::2],correct[1::2])),
                            different=sum(a["pred"] != b["pred"] for a,b in zip(predictions[::2],predictions[1::2])),
                            swaps=sum(len(p["swaps"]) for p in predictions),
                            links=sum(len(p["links"]) for p in predictions))
        out[media] = dict(questions=n, mean_keep=sum(r["k"] for r in rows)/n, modes=modes)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=12, choices=range(1, 13))
    parser.add_argument("--out", type=Path, default=Path("runs/guard-dev"))
    args = parser.parse_args()
    from .media import VideoRunner
    from .benchmark import clean, save
    runner = VideoRunner()
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for typ, key, j, name, frames, times, q, choices, truth in examples(args.limit):
        record = runner.run(frames, times, q, choices, verify=True)
        record.update(media=typ, source=key, member=name, index=j)
        for m, item in record["results"].items():
            item["correct"] = item["pred"] == truth if choices else clean(item["pred"]) == clean(truth)
        records.append(record)
        print(typ, name, record["k"], {k:p["pred"] for k,p in record["results"].items()}, flush=True)
        save(args.out/"records.json", records)
    summary = report(records)
    print(summary)
    save(args.out/"summary.json", summary)


if __name__ == "__main__":
    main()
