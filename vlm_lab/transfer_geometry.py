"""Inspect same-image overlap and annotated object coverage after inference."""
import argparse
import json
from pathlib import Path
import numpy as np

from .diagnostics import overlap
from .gqa import ROOT
from .results import load


def compute(pairs, areas):
    keys = ("adaptive","single","joint")
    result = {}
    for name in keys:
        iou, own, other = [], [], []
        for image in pairs:
            a,b = [r["modes"][name]["kept"] for r in image["rows"]]
            iou.append(len(set(a)&set(b)) / len(set(a)|set(b)))
            for row,k,l in zip(image["rows"],(a,b),(b,a),strict=True):
                weight = areas[row["qid"]]
                own.append(weight[k].sum())
                other.append(weight[l].sum())
        result[name]=dict(iou=round(100*float(np.mean(iou)),4),
                          coverage=round(100*float(np.mean(own)),4),
                          other_coverage=round(100*float(np.mean(other)),4))
    return result


def export(folder):
    from PIL import Image
    pairs = load(folder/"records.json")
    source = {p["image"]:p for p in load(ROOT/"pairs.json") if p["split"]=="dev"}
    if len(pairs)!=24 or set(p["image"] for p in pairs) != set(source):
        raise ValueError("Expected the complete development split")
    areas = {}
    for pair in pairs:
        item = source[pair["image"]]
        with Image.open(ROOT/(pair["image"]+".jpg")) as im:
            for q in item["items"]:
                areas[q["qid"]] = overlap(q["box"], *im.size)
    summary = compute(pairs, areas)
    (folder/"geometry.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    export(p.parse_args().archive)
