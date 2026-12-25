"""Run the fixed paired GQA study. Interrupted jobs resume at image boundaries."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import random
import re
import string
import time

import torch
import transformers
from PIL import Image

from .gqa import ROOT
from .llava import MODES, Runner
from .policy import Policy, norm, select


def clean(s):
    s = " ".join(s.lower().strip().strip(string.punctuation).split())
    return re.sub(r"^(a|an|the) ", "", s)


def load_image(p):
    path = ROOT / (p["image"] + ".jpg")
    if hashlib.sha256(path.read_bytes()).hexdigest() != p["sha256"]:
        raise ValueError(path)
    with Image.open(path) as f:
        return f.convert("RGB")


def save(path, data):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def calibrate(scores, target=192):
    cfg = Policy()
    cdf = norm(scores.sort(dim=1, descending=True).values).cumsum(1)
    lo, hi = 0., 1.
    for _ in range(24):
        mid = (lo+hi)/2
        counts = ((cdf < mid).sum(1)+1).clamp(cfg.minimum, cfg.maximum)
        if counts.float().mean() < target:
            lo = mid
        else:
            hi = mid
    return replace(cfg, mass=hi)


def setup(runner, dev, test, dest):
    info = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
            "transformers": transformers.__version__, "config": asdict(Policy()), "checks": [],
            "sample": [{"image": p["image"], "split": p["split"], "sha256": p["sha256"],
                        "qids": [q["qid"] for q in p["items"]]} for p in dev+test]}
    manifest = dest/"design.json"
    if manifest.exists():
        frozen = read(manifest)
        for key in ("sample", "torch", "transformers", "gpu"):
            if frozen[key] != info[key]:
                raise RuntimeError("Run in a fresh output folder")
        return frozen
    scores = []
    for i, p in enumerate(dev):
        im = load_image(p)
        for q in p["items"]:
            text = q["question"]
            if i < 4:
                ref = runner.reference(im, text)
                got = runner.run(im, text)
                if ref != got["ids"]:
                    raise RuntimeError((q["qid"], ref, got["ids"]))
                info["checks"].append(dict(qid=q["qid"], generate=ref, replay=got["ids"]))
            scores.append(runner.run(im, text, "adaptive", score_only=True))
    cfg = calibrate(torch.stack(scores))
    info.update(config=asdict(cfg), dev_counts=[len(select(s, cfg)) for s in scores])
    save(dest/"calibration.json", info)
    print("calibrated", cfg, flush=True)
    counts = []
    for i, p in enumerate(test):
        im = load_image(p)
        for q in p["items"]:
            s = runner.run(im, q["question"], "adaptive", cfg, score_only=True)
            counts.append(len(select(s, cfg)))
    info.update(budget=round(sum(counts)/len(counts)), planned=counts)
    save(manifest, info)
    return info


def evaluate(runner, test, design, dest):
    cfg = Policy(**design["config"])
    k = design["budget"]
    im = load_image(test[0])
    for m in MODES:
        if m != "swap":
            runner.run(im, test[0]["items"][0]["question"], m, cfg, k)
    start = time.perf_counter()
    print("fixed budget", k, flush=True)
    for i, p in enumerate(test):
        path = dest/f"pair-{i:03d}.json"
        if path.exists():
            if read(path)["image"] != p["image"]:
                raise ValueError(path)
            continue
        im = load_image(p)
        rows = [dict(qid=q["qid"], kind=q["kind"], results={}) for q in p["items"]]
        tasks = [(j, m) for j in (0, 1) for m in MODES if m != "swap"]
        random.Random(i+15).shuffle(tasks)
        for j, m in tasks + [(0, "swap"), (1, "swap")]:
            q = p["items"][j]
            other = rows[1-j]["results"]["fixed"]["kept"] if m == "swap" else None
            out = runner.run(im, q["question"], m, cfg, k, other)
            out["correct"] = clean(out["prediction"]) == clean(q["answer"])
            if m == "full":
                del out["kept"]
            rows[j]["results"][m] = out
        for row in rows:
            r = row["results"]
            assert r["adaptive"]["kept"] == r["fusion"]["kept"]
            assert len(r["fixed"]["kept"]) == k
        save(path, dict(image=p["image"], rows=rows))
        print(i+1, "of", len(test), round(time.perf_counter()-start, 1), "s", flush=True)

    # Extra repeats on the same inputs, separate from accuracy runs.
    repeat = dest/"timing.json"
    if not repeat.exists():
        measurements = []
        methods = ["full", "uniform", "zip", "fixed", "adaptive", "fusion"]
        for trial in range(3):
            for i, p in enumerate(test[:4]):
                im = load_image(p)
                for j, q in enumerate(p["items"]):
                    offset = (8*trial+i*2+j) % len(methods)
                    for m in methods[offset:]+methods[:offset]:
                        r = runner.run(im, q["question"], m, cfg, k)
                        measurements.append(dict(trial=trial, qid=q["qid"], mode=m,
                                                 ttft=r["ttft"], mib=r["mib"], ids=r["ids"]))
            print("repeat", trial+1, flush=True)
        save(repeat, measurements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/gqa"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pairs = read(ROOT/"pairs.json")
    dev, test = [list(filter(lambda x: x["split"] == split, pairs)) for split in ("dev", "test")]
    assert len(dev) == 24 and len(test) == 128 and len({p["image"] for p in pairs}) == 152
    runner = Runner()
    design = setup(runner, dev, test, args.out)
    evaluate(runner, test, design, args.out)


if __name__ == "__main__":
    main()
