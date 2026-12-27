"""Confirm the frozen cut, without changing any hyperparameters, on 32 other GQA images."""
import hashlib
from pathlib import Path

from PIL import Image
from .benchmark import read, save, clean
from .delayed import delayed, CUT
from .llava import Runner
from .policy import Policy
from .refine_data import FOLDER, N
from .temporal_data import fingerprint

OUT = Path("runs/refine/hold")


def main():
    pairs = read(FOLDER/"pairs.json")
    cfg = Policy(**read(Path("examples/gqa/design.json"))["config"])
    if len(pairs)!=N or CUT!=16:
        raise ValueError("Expected the fixed out-of-sample check")
    meta = dict(depth=CUT, inputs=[dict(image=p["image"], sha256=p["sha256"],
                                       qids=[q["qid"] for q in p["items"]]) for p in pairs],
                refine={f:fingerprint(Path(__file__).with_name(f)) for f in
                        ("llava.py","policy.py","delayed.py","refine_data.py","refine_hold.py")})
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/"design.json"
    if path.exists() and read(path)!=meta:
        raise ValueError("Study changed")
    save(path,meta)
    r = Runner()
    for i,p in enumerate(pairs):
        path = OUT/f"source-{i:03}.json"
        if path.exists():
            if read(path)["image"]!=p["image"]:
                raise ValueError("Source changed")
            continue
        src = FOLDER/(p["image"]+".jpg")
        if hashlib.sha256(src.read_bytes()).hexdigest()!=p["sha256"]:
            raise ValueError("Input changed")
        with Image.open(src) as raw:
            im = raw.convert("RGB")
        rows = []
        for item in p["items"]:
            q = item["question"]
            answers = dict(full=r.run(im,q),fusion=r.run(im,q,"fusion",cfg),late=delayed(r,im,q,cfg))
            if answers["late"]["kept"]!=answers["fusion"]["kept"]:
                raise ValueError("Changed indices")
            for m,x in answers.items():
                x["correct"] = clean(x["prediction"])==clean(item["answer"])
                if m=="full":
                    del x["kept"]
            rows.append(dict(qid=item["qid"],results=answers))
        save(path,dict(image=p["image"],rows=rows))
        print("hold",i+1,"of",N,flush=True)


if __name__=="__main__":
    main()
