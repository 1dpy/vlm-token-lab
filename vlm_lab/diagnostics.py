"""Extra diagnostics from local boxes. No ground truth is fed to inference."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .results import load, METHODS, pct
from .gqa import ROOT


def overlap(box, width, height):
    a, b, w, h = box
    side = max(width, height)
    x = (width*a + (side-width)//2)/side
    y = (height*b + (side-height)//2)/side
    right, bottom = x+w*width/side, y+h*height/side
    i = np.arange(24)/24
    rows = np.maximum(0., np.minimum(i+1/24, bottom)-np.maximum(i, y))
    cols = np.maximum(0., np.minimum(i+1/24, right)-np.maximum(i, x))
    return np.outer(rows, cols).flatten() / ((right-x)*(bottom-y))


def diagnostic(records, directory):
    meta = {p["image"]: p for p in load(ROOT/"pairs.json")}
    coverage = []
    timings = []
    for i, p in enumerate(records):
        with Image.open(ROOT/(p["image"]+".jpg")) as im:
            size = im.size
        for j, q in enumerate(p["rows"]):
            a = meta[p["image"]]["items"][j]
            assert q["qid"] == a["qid"]
            weight = overlap(a["box"], *size)
            vals = [weight[q["results"][m]["kept"]].sum() for m in ("fixed", "swap", "adaptive", "uniform")]
            coverage.append(vals)
            timings.append([q["results"][m]["ttft"] for m in METHODS])
    with (directory/"coverage.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["qid", "fixed", "swap", "adaptive", "uniform"])
        for q, vector in zip([q for p in records for q in p["rows"]], coverage, strict=True):
            writer.writerow([q["qid"]]+[round(v, 8) for v in vector])
    analyze(directory, timings)


def analyze(directory, timings):
    values = np.loadtxt(directory/"coverage.csv", delimiter=",", skiprows=1, usecols=(1, 2, 3, 4))
    cov = {m: round(float(np.mean(values[:, j]))*100, 3)
           for j, m in enumerate(("fixed", "swap", "adaptive", "uniform"))}
    diffs = (values[:, 0]-values[:, 1]).reshape(-1, 2).mean(1)*100
    indices = np.random.default_rng(1205).integers(len(diffs), size=(5000, len(diffs)))
    means = diffs[indices].mean(1)
    cov.update(delta=round(float(diffs.mean()), 3), low=pct(means, 2.5), high=pct(means, 97.5))
    segments = [{m:pct(chunk[:, j]) for j, m in enumerate(METHODS)}
                for chunk in np.array_split(np.array(timings), 4)]
    out = dict(coverage=cov, time_quarters=segments)
    (directory/"diagnostics.json").write_text(json.dumps(out, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    diagnostic(load(args.folder/"records.json"), args.folder)
