"""Does the same paired evidence rule run on 24x24 LLaVA features? Development only."""
import argparse
from dataclasses import dataclass, replace, asdict
from pathlib import Path

import numpy as np

from .benchmark import clean, load_image, read, save
from .evidence import make_plan, Settings
from .gqa import ROOT
from .llava import Runner
from .policy import Policy

VARIANTS = ("single", "pair", "merge", "joint")
REFERENCE = "Describe this image."


@dataclass(frozen=True)
class ImageGuide:
    neutral: np.ndarray
    mode: str

    def select(self, visual, question, k):
        if self.mode not in VARIANTS:
            raise ValueError("Unknown image treatment")
        return make_plan(visual, question.detach().cpu().numpy(), self.neutral, (1,24,24),
                         budget=k, pairs=self.mode in ("pair","joint"),
                         fuse=self.mode in ("merge","joint"))


def develop(design, pairs):
    dev = [p for p in pairs if p["split"] == "dev"]
    sample = [x for x in design["sample"] if x["split"] == "dev"]
    actual = [dict(image=p["image"], sha256=p["sha256"], split="dev",
                   qids=[q["qid"] for q in p["items"]]) for p in dev]
    if actual != sample or len(dev) != 24 or len(design["dev_counts"]) != 48:
        raise ValueError("Development inputs do not match the calibrated study")
    return dev


def summarize(pairs):
    rows = [r for p in pairs for r in p["rows"]]
    summary = {}
    for mode in ("adaptive", "fusion", *VARIANTS):
        results = [r["modes"][mode] for r in rows]
        hits = [s["correct"] for s in results]
        summary[mode] = dict(correct=sum(hits), both=sum(x and y for x,y in zip(hits[::2],hits[1::2])),
                             swaps=sum(len(s.get("swaps",[])) for s in results),
                             fused=sum(s["fused"] for s in results))
    for a,b in (("joint","single"), ("joint","fusion"), ("joint","pair"), ("joint","merge")):
        d = [int(r["modes"][a]["correct"])-int(r["modes"][b]["correct"]) for r in rows]
        summary[a+"-"+b] = dict(gain=d.count(1),loss=d.count(-1))
    return dict(questions=len(rows), mean_k=sum(r["k"] for r in rows)/len(rows), modes=summary)


def verify_results(records, design, data):
    dev = develop(design, data)
    for i, (p, expected) in enumerate(zip(records, dev, strict=True)):
        if p["image"] != expected["image"]:
            raise ValueError("Unexpected image")
        for j,(r,q) in enumerate(zip(p["rows"], expected["items"], strict=True)):
            if r["qid"] != q["qid"] or r["k"] != design["dev_counts"][2*i+j]:
                raise ValueError("Question or budget mismatch")
            if set(r["modes"]) != {"adaptive", "fusion", *VARIANTS}:
                raise ValueError("Incomplete ablation")
            for x in r["modes"].values():
                if x["correct"] != (clean(x["prediction"]) == clean(q["answer"])):
                    raise ValueError("Incorrect grade")
    return summarize(records)


def run(design, out):
    data = develop(design, read(ROOT/"pairs.json"))
    cfg = Policy(**design["config"])
    runner = Runner()
    records = []
    out.mkdir(parents=True,exist_ok=True)
    for i, p in enumerate(data):
        image = load_image(p)
        neutral = runner.run(image, REFERENCE, "adaptive", replace(cfg, prior=0.),
                             score_only=True).numpy()
        pair = dict(image=p["image"], rows=[])
        for j, q in enumerate(p["items"]):
            k = design["dev_counts"][2*i+j]
            row = dict(qid=q["qid"], k=k, modes={})
            for name in ("adaptive","fusion",*VARIANTS):
                guide = ImageGuide(neutral,name) if name in VARIANTS else None
                mode = "adaptive" if guide else name
                result = runner.run(image, q["question"], mode, cfg, guide=guide, matched_count=k)
                check = result.pop("budget_check")
                if row.setdefault("budget_check",check) != check:
                    raise RuntimeError("Unstable scores across conditions")
                if name=="adaptive" and any(z["count"]!=k for z in check.values()):
                    print("threshold",q["qid"],"frozen",k,check,flush=True)
                if result["count"] != k:
                    raise ValueError("Matched budget drift")
                # A neutral probe is shared by this image. No latency claims.
                for key in ("elapsed","mib","ttft","stages","count"):
                    del result[key]
                if guide:
                    for key in ("response","score"):
                        value = result.pop(key)
                        if row.setdefault(key,value) != value:
                            raise RuntimeError("Different scores within an ablation")
                result["correct"] = clean(result["prediction"]) == clean(q["answer"])
                row["modes"][name] = result
            for a,b in (("adaptive","fusion"),("single","merge"),("pair","joint")):
                if row["modes"][a]["kept"] != row["modes"][b]["kept"]:
                    raise RuntimeError("Matched masks diverged")
            pair["rows"].append(row)
        records.append(pair)
        save(out/"records.json", records)
        print(i+1, "of", len(data), flush=True)
    save(out/"design.json", dict(prompt=REFERENCE, model="LLaVA-1.5-7B",
                                 policy=asdict(cfg), settings=asdict(Settings()), split="dev"))
    summary = verify_results(records, design, read(ROOT/"pairs.json"))
    save(out/"summary.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=Path("examples/gqa/design.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/image-transfer"))
    parser.add_argument("--verify", type=Path, help="Regrade an archive with original local labels")
    args = parser.parse_args()
    if args.verify:
        stats = verify_results(read(args.verify/"records.json"), read(args.design), read(ROOT/"pairs.json"))
        if stats != read(args.verify/"summary.json"):
            raise ValueError("Recomputed summary differs")
        print("Verified",stats["questions"],"questions")
    else:
        run(read(args.design),args.out)
