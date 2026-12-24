"""Summarize paired predictions, without loading a model or using the network."""
import argparse
import json
from pathlib import Path
from statistics import mean
from string import punctuation, whitespace

LABELS = {"original": "未压缩", "full": "整句打分", "body": "去掉指令", "noun": "只看目标词",
          "checker": "棋盘格", "local": "目标词＋分区"}


def correct(text, expected):
    return text.lower().strip(punctuation + whitespace) == expected


def coverage(counts, keep):
    return sum(counts[i] for i in keep) / sum(counts)


def summarize(scenes, method):
    if not scenes:
        raise ValueError("No data")
    hits = paired = losses = gains = swapped_hits = changed = 0
    overlap, advantages, target = [], [], []
    for scene in scenes:
        both = True
        selected = []
        for shape, other in (("square", "circle"), ("circle", "square")):
            case = scene["cases"][shape]
            base = correct(case["original"], scene[shape])
            if method == "original":
                both &= base
                hits += base
                continue
            info = case["methods"][method]
            keep = info["keep"]
            if len(keep) != 32 or sorted(set(keep)) != keep or not (0 <= keep[0] <= keep[-1] < 64):
                raise ValueError("Expected 32 sorted, unique positions")
            selected.append(set(keep))
            hit = correct(info["answer"], scene[shape])
            swapped = correct(info["swapped"], scene[shape])
            both &= hit
            hits += hit
            swapped_hits += swapped
            changed += hit != swapped
            losses += base and not hit
            gains += not base and hit
            on = coverage(scene["pixel_counts"][shape], keep)
            off = coverage(scene["pixel_counts"][other], keep)
            target.append(on)
            advantages.append(on - off)
        paired += both
        if selected:
            overlap.append(len(selected[0] & selected[1]))
    row = {"method": method, "correct": hits, "both_correct": paired}
    if method != "original":
        row.update(lost=losses, gained=gains, swapped_correct=swapped_hits, swap_flips=changed,
                   mean_shared=round(mean(overlap), 3), identical_pairs=overlap.count(32),
                   target_pct=round(100 * mean(target), 2),
                   target_minus_other_pp=round(100 * mean(advantages), 2))
    return row


def summary(data):
    scenes = data["scenes"]
    return {"images": len(scenes), "questions": len(scenes) * 2,
            "rows": [summarize(scenes, key) for key in LABELS]}


def page(data):
    template = Path(__file__).with_name("paired.html").read_text(encoding="utf-8")
    payload = {"data": data, "summary": summary(data), "labels": LABELS}
    safe = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("__RUN_DATA__", safe)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/paired.html"))
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    result = json.dumps(summary(data), ensure_ascii=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page(data), encoding="utf-8")
    args.output.with_suffix(".summary.json").write_text(result + "\n", encoding="utf-8")
    print(result)
