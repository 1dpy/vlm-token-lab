"""Evaluate the paired spatial study using the standard library only."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .paired_report import correct, coverage

LABELS = {"original": "未压缩", "even": "棋盘格 A", "odd": "棋盘格 B", "global": "全局整句",
          "local": "分区整句", "noun": "分区目标词", "delta": "分区差值", "fused": "差值＋融合",
          "swapped": "差值交换选区"}
SHAPES = ("square", "circle")


def answer(case, method):
    if method == "original":
        return case["original"]
    return case["methods"][method]["answer"]


def hits(scene, method):
    return [int(correct(answer(scene["cases"][shape], method), scene[shape])) for shape in SHAPES]


def stats(scenes, method):
    if not scenes:
        raise ValueError("No scenes")
    paired = [hits(s, method) for s in scenes]
    row = {"method": method, "correct": sum(map(sum, paired)),
           "both": sum(map(all, paired)), "questions": 2 * len(scenes)}
    if method == "original":
        return row
    fractions = []
    for scene in scenes:
        for shape in SHAPES:
            keep = scene["cases"][shape]["methods"][method]["keep"]
            if len(keep) != 32 or keep != sorted(set(keep)) or keep[0] < 0 or keep[-1] >= 64:
                raise ValueError("Invalid mask")
            fractions.append(coverage(scene["pixel_counts"][shape], keep))
    row["target_pct"] = round(100 * mean(fractions), 2)
    return row


def compare(scenes, before, after, repeats=5000, seed=31027):
    """Resample whole layouts: both sizes and both questions always stay together."""
    groups = defaultdict(list)
    for scene in scenes:
        groups[scene["layout"]].extend(b-a for a, b in zip(hits(scene, before), hits(scene, after)))
    values = [x for g in groups.values() for x in g]
    if not values or any(len(g) != 4 for g in groups.values()):
        raise ValueError("Expected four questions per layout")
    totals = list(map(sum, groups.values()))
    rng = random.Random(seed)
    samples = sorted(sum(rng.choices(totals, k=len(totals))) for _ in range(repeats))
    pp = lambda n: round(100 * n / len(values), 2)
    return {"before": before, "after": after, "fixed": values.count(1),
            "broken": values.count(-1), "difference_pp": pp(sum(values)),
            "interval_pp": [pp(samples[int((repeats-1)*p)]) for p in (0.025, 0.975)]}


def summarize(data):
    scenes = data["scenes"]
    ids = {(s["layout"], s["size"]) for s in scenes}
    layouts = {s["layout"] for s in scenes}
    if (not scenes or len(ids) != len(scenes)
            or ids != {(i, n) for i in layouts for n in (96, 192)}):
        raise ValueError("Each layout requires one small and one large image")
    tables = {k: [stats(subset, method) for method in LABELS]
              for k, subset in [("all", scenes), ("small", [s for s in scenes if s["size"] == 96]),
                                ("large", [s for s in scenes if s["size"] == 192])]}
    contrasts = [("noun", "delta"), ("delta", "fused"), ("global", "local"),
                 ("local", "noun"), ("swapped", "delta"), ("even", "odd")]
    grids = {key: mean(row["correct"] for row in rows if row["method"] in ("even", "odd"))
             for key, rows in tables.items()}
    return {"layouts": len(layouts), "tables": tables, "grid_mean_correct": grids,
            "comparisons": [compare(scenes, a, b) for a, b in contrasts]}


def page(data, result):
    template = Path(__file__).with_name("spatial.html").read_text(encoding="utf-8")
    payload = json.dumps({"data": data, "result": result, "labels": LABELS},
                         ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return template.replace("__DATA__", payload.replace("<", r"\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/spatial.html"))
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    result = summarize(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page(data, result), encoding="utf-8")
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in result["tables"]["all"] + result["comparisons"]:
        print(row)
