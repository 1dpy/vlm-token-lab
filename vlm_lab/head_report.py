"""Build the stage-two lesson from the measured QKV trace and frozen test set."""
import argparse
import json
from pathlib import Path
from statistics import mean
from .paired_report import coverage
from .spatial_report import compare, stats, SHAPES

LABELS = {"original": "完整输入", "even": "棋盘格 A", "odd": "棋盘格 B",
          "delta": "第 3 层差值", "pooled": "同层全部头",
          "focused": "校准选出的三头", "swapped": "交换三头选区"}


def summarize(test):
    scenes = test["scenes"]
    rows = []
    for method in LABELS:
        row = stats(scenes, method)
        if method != "original":
            diff, shared = [], []
            for s in scenes:
                square, circle = [s["cases"][k]["methods"][method]["keep"] for k in SHAPES]
                shared.append(len(set(square) & set(circle)))
                for k, other, keep in [("square", "circle", square), ("circle", "square", circle)]:
                    counts = s["pixel_counts"]
                    diff.append(coverage(counts[k], keep) - coverage(counts[other], keep))
            row.update(advantage_pp=round(mean(diff)*100, 2), shared=round(mean(shared), 2))
        rows.append(row)
    return {"rows": rows, "comparisons": [compare(scenes, key, "focused")
                                         for key in ("pooled", "swapped", "delta")]}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def build(folder):
    dev, test, trace = [read(folder / (k + ".json")) for k in ("calibration", "test", "trace")]
    selected = dev["head_ids_zero_based"]
    if selected != test["head_ids_zero_based"] or selected[0] != (
            9 * trace["layer_zero_based"] + trace["head_zero_based"]):
        raise ValueError("Record mismatches the calibrated head IDs")
    result = summarize(test)
    sample = test["scenes"][0]
    if any(sample[k] != v for k, v in trace["spec"].items()):
        raise ValueError("Trace image is not the first test case")
    payload = {"scores": dev["scores"], "chosen": selected, "trace": trace,
               "labels": LABELS, "results": result, "colors": test["colors"], "sample": sample}
    template = Path(__file__).with_name("heads.html").read_text(encoding="utf-8")
    safe = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return result, template.replace("__HEADS__", safe.replace("<", r"\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("runs/heads"))
    folder = parser.parse_args().folder
    report, html = build(folder)
    (folder / "index.html").write_text(html, encoding="utf-8")
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (folder / "summary.json").write_text(text+"\n", encoding="utf-8")
    print(text)
