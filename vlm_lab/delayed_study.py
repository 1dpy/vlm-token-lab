"""Experiment 14. Cross cut depth and fusion on the existing GQA questions."""
from pathlib import Path
import torch
from .benchmark import clean, load_image, read, save
from .delayed import CUT, delayed
from .llava import Runner
from .policy import Policy
from .temporal_data import fingerprint

OUT = Path("runs/refine/image")
ORDER = ("full", "fusion", "late")


def main():
    base = Path("examples/gqa")
    archive = read(base/"records.json")
    cfg = Policy(**read(base/"design.json")["config"])
    data = [p for p in read(Path("data/gqa/pairs.json")) if p["split"] == "test"]
    OUT.mkdir(exist_ok=True, parents=True)
    signature = dict(depth=CUT, methods=list(ORDER), rounds=3, device=torch.cuda.get_device_name(),
                     base=fingerprint(base/"records.json"), version=str(torch.__version__),
                     refine={f:fingerprint(Path(__file__).with_name(f)) for f in
                             ("delayed.py", "delayed_study.py", "llava.py", "policy.py")})
    path = OUT/"design.json"
    if path.exists() and read(path) != signature:
        raise RuntimeError("Incompatible run directory")
    save(path, signature)
    r = Runner()
    new = []
    for i, (p, ref) in enumerate(zip(data, archive, strict=True)):
        path = OUT/f"source-{i:03}.json"
        if ref["image"] != p["image"]:
            raise ValueError("Image order")
        if not path.exists():
            im = load_image(p)
            rows = []
            for j, (item, src) in enumerate(zip(p["items"], ref["rows"], strict=True)):
                if item["qid"] != src["qid"]:
                    raise ValueError("Question order")
                result = {}
                for m in (("late","late_drop") if (i+j)%2 else ("late_drop","late")):
                    ans = delayed(r, im, item["question"], cfg, fuse=m=="late")
                    if ans.pop("kept") != src["results"]["fusion"]["kept"]:
                        raise ValueError("Selection changed")
                    if m=="late" and ans["fused"] != src["results"]["fusion"]["fused"]:
                        raise ValueError("Assignments changed")
                    ans["correct"] = clean(ans["prediction"]) == clean(item["answer"])
                    result[m] = ans
                rows.append(dict(qid=item["qid"], results=result))
            save(path, dict(image=p["image"], rows=rows))
        new.append(read(path))
        if new[-1]["image"] != p["image"]:
            raise ValueError("Bad resume order")
        if i%8 == 7:
            print("images", i+1, "late, drop",
                  [sum(b["results"][m]["correct"] for a in new for b in a["rows"])
                   for m in ("late","late_drop")], flush=True)
    if (OUT/"timing.json").exists():
        return
    def evaluate(m):
        if m=="late":
            return delayed(r, im, item["question"], cfg)
        return r.run(im, item["question"], m, cfg)
    results = []
    for trial in range(3):
        for i, p in enumerate(data[:4]):
            im = load_image(p)
            for j, item in enumerate(p["items"]):
                if not results:
                    for m in ORDER:
                        evaluate(m)
                offset = (trial+2*i+j)%3
                for m in ORDER[offset:]+ORDER[:offset]:
                    ans = evaluate(m)
                    ref = (new if m=="late" else archive)[i]["rows"][j]["results"][m]
                    if ans["ids"] != ref["ids"]:
                        raise ValueError("Timing output changed")
                    results.append(dict(trial=trial, qid=item["qid"], mode=m, ttft=ans["ttft"],
                                        mib=ans["mib"], ids=ans["ids"]))
        print("timed", trial+1, flush=True)
    save(OUT/"timing.json", results)


if __name__ == "__main__":
    main()
