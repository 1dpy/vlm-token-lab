"""Audit and summarize paired data. The archived analysis only requires NumPy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

METHODS = ("full", "uniform", "zip", "fixed", "swap", "adaptive", "fusion")
CONTRASTS = [("fusion", "full"), ("fusion", "zip"), ("fusion", "uniform"),
             ("fixed", "swap"), ("adaptive", "fixed"), ("fusion", "adaptive")]


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def audit(design, pairs):
    samples = [p for p in design["sample"] if p["split"] == "test"]
    assert len(samples) == len(pairs) == 128
    assert len(set(p["image"] for p in design["sample"])) == len(design["sample"]) == 152
    assert len(design["checks"]) == 8 and all(c["generate"] == c["replay"] for c in design["checks"])
    counts, seen = [], set()
    for sample, p in zip(samples, pairs):
        assert p["image"] == sample["image"]
        assert [q["qid"] for q in p["rows"]] == sample["qids"]
        assert len(p["rows"]) == 2
        for j, q in enumerate(p["rows"]):
            assert q["qid"] not in seen
            seen.add(q["qid"])
            result = q["results"]
            assert set(result) == set(METHODS)
            for mode, r in result.items():
                assert isinstance(r["correct"], bool) and r["ttft"] > 0 and r["mib"] > 0
                if mode == "full":
                    assert r["count"] == 576
                    continue
                k = r["count"]
                assert len(set(r["kept"])) == len(r["kept"]) == k - int(mode == "zip")
                assert 0 <= min(r["kept"]) <= max(r["kept"]) < 576
                if mode in ("adaptive", "fusion"):
                    assert 64 <= k <= 320 and 0 <= r["fused"] <= 576-k
                else:
                    assert k == design["budget"]
            assert result["swap"]["kept"] == p["rows"][1-j]["results"]["fixed"]["kept"]
            assert result["adaptive"]["kept"] == result["fusion"]["kept"]
            counts.append(result["fusion"]["count"])
    assert abs(np.mean(counts)-design["budget"]) <= .5
    return sum(a != b for a, b in zip(counts, design["planned"], strict=True))


def pct(values, point=50):
    return round(float(np.percentile(values, point)), 4)


def contrast(a, b, indices):
    delta = a.astype(int)-b.astype(int)
    by_image = delta.reshape(-1, 2).mean(axis=1)
    replicates = by_image[indices].mean(axis=1)*100
    return dict(gain=int((delta == 1).sum()), loss=int((delta == -1).sum()),
                pp=round(float(delta.mean()*100), 4), low=pct(replicates, 2.5), high=pct(replicates, 97.5))


def timing(records):
    return dict(median_ms=pct([r["ttft"] for r in records]), p95_ms=pct([r["ttft"] for r in records], 95),
                peak_mib=max(r["mib"] for r in records))


def summarize(design, pairs, repeat):
    drift = audit(design, pairs)
    rows = [q for p in pairs for q in p["rows"]]
    n = len(rows)
    kinds = sorted(set(q["kind"] for q in rows))
    stats, success, repeats = {}, {}, {}
    for mode in METHODS:
        records = [q["results"][mode] for q in rows]
        success[mode] = correct = np.array([r["correct"] for r in records])
        counts = [r["count"] for r in records]
        stats[mode] = dict(correct=int(correct.sum()), accuracy=round(float(correct.mean()*100), 4),
                           both=int(correct.reshape(-1, 2).all(axis=1).sum()),
                           mean=round(float(np.mean(counts)), 4), minimum=min(counts), maximum=max(counts),
                           median=pct(counts), p10=pct(counts, 10), p90=pct(counts, 90),
                           fused=round(sum(r["fused"] for r in records)/n, 4),
                           elapsed_ms=pct([r["elapsed"] for r in records]), **timing(records))
        stats[mode]["by_kind"] = {k: [sum(q["results"][mode]["correct"] for q in rows if q["kind"] == k),
                                      sum(q["kind"] == k for q in rows)] for k in kinds}
        if mode != "swap":
            measures = [r for r in repeat if r["mode"] == mode]
            expected = {q["qid"]: q["results"][mode]["ids"] for q in rows[:8]}
            assert len(measures) == len(set((x["trial"], x["qid"]) for x in measures)) == 24
            repeats[mode] = dict(**timing(measures), changed=sum(r["ids"] != expected[r["qid"]] for r in measures))
    indices = np.random.default_rng(1205).integers(len(pairs), size=(5000, len(pairs)))
    changes = {a+"-"+b: contrast(success[a], success[b], indices) for a, b in CONTRASTS}
    for a, b in CONTRASTS:
        changes[a+"-"+b]["text_changes"] = sum(
            q["results"][a]["prediction"] != q["results"][b]["prediction"] for q in rows)
        ratio = np.array([q["results"][a]["ttft"]/q["results"][b]["ttft"] for q in rows])
        changes[a+"-"+b]["paired_ratio"] = pct(ratio)
    iou = []
    for p in pairs:
        a, b = [set(q["results"]["fixed"]["kept"]) for q in p["rows"]]
        iou.append(len(a & b)/len(a | b))
    shared = [len(set(p["rows"][0]["results"]["fixed"]["kept"]) &
                  set(p["rows"][1]["results"]["fixed"]["kept"])) for p in pairs]
    return dict(n=n, planned_drift=drift, mean_iou=round(float(np.mean(iou)), 5),
                shared=dict(mean=float(np.mean(shared)), low=min(shared), high=max(shared)),
                modes=stats, contrasts=changes, repeat=repeats)


def export(path, dest, verify_labels=False):
    dest.mkdir(exist_ok=True, parents=True)
    design = load(path/"design.json")
    repeat = load(path/"timing.json")
    pairs = (load(path/"records.json") if (path/"records.json").exists()
             else [load(p) for p in sorted(path.glob("pair-*.json"))])
    report = summarize(design, pairs, repeat)
    if verify_labels:
        from .benchmark import clean
        from .gqa import ROOT
        labels = {q["qid"]: q["answer"] for p in load(ROOT/"pairs.json") for q in p["items"]}
        for p in pairs:
            for q in p["rows"]:
                for r in q["results"].values():
                    assert r["correct"] == (clean(r["prediction"]) == clean(labels[q["qid"]]))
    for name, data in [("design", design), ("timing", repeat), ("records", pairs), ("summary", report)]:
        text = json.dumps(data, ensure_ascii=False, indent=2 if name == "summary" else None)
        (dest/(name+".json")).write_text(text+"\n", encoding="utf8")
    with (dest/"scores.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["image", "qid", "kind", "mode", "prediction", "correct", "count", "fused", "ttft_ms", "peak_mib"])
        for p in pairs:
            for q in p["rows"]:
                for m in METHODS:
                    r = q["results"][m]
                    pred = r["prediction"]
                    if pred.startswith(("=", "+", "-", "@")):
                        pred = "'"+pred
                    writer.writerow([p["image"], q["qid"], q["kind"], m, pred, int(r["correct"]),
                                     r["count"], r["fused"], r["ttft"], r["mib"]])
    print("verified", report["n"], "questions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-labels", action="store_true")
    args = parser.parse_args()
    export(args.input, args.output, args.verify_labels)
