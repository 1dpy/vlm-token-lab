"""Additional GQA validation images, disjoint from experiments 05 and 08."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile, crc32

from PIL import Image
from .gqa import Archive, ROOT, make_pairs, member

FOLDER = ROOT/"detail"
N_FIT, N_HOLD = 128,64


def new_pairs():
    prior=json.loads((ROOT/"pairs.json").read_text(encoding="utf8"))
    questions=json.loads((ROOT/"val_balanced_questions.json").read_bytes())
    graphs=json.loads((ROOT/"val_sceneGraphs.json").read_bytes())
    pool=make_pairs(questions,graphs,len(prior)+N_FIT+N_HOLD)
    seen={p["image"] for p in prior}
    extra=[p for p in pool if p["image"] not in seen][:N_FIT+N_HOLD]
    if len(seen)!=152 or len(extra)!=N_FIT+N_HOLD:
        raise ValueError("Expected 152 prior sources and 192 other images")
    for i,pair in enumerate(extra):
        pair["split"]="fit" if i<N_FIT else "hold"
    return extra


def main():
    FOLDER.mkdir(exist_ok=True,parents=True)
    pairs=new_pairs()
    source=Archive("images.zip")
    with ZipFile(source) as z:
        info={Path(m.filename).stem:m for m in z.infolist() if m.filename.endswith(".jpg")}

    def save(pair):
        key=pair["image"]
        archive=info[key]
        path=FOLDER/(key+".jpg")
        try:
            data=path.read_bytes() if path.exists() else member(source.url,archive)
            if crc32(data)!=archive.CRC:
                raise ValueError("CRC mismatch: "+key)
            if not path.exists():
                path.write_bytes(data)
            with Image.open(path) as im:
                im.verify()
            pair["sha256"]=hashlib.sha256(data).hexdigest()
        except OSError as e:
            print(key,type(e).__name__,flush=True)

    for phase in ("fit","hold"):
        selected=[p for p in pairs if p["split"]==phase]
        for attempt in range(3):
            missing=[p for p in selected if "sha256" not in p]
            if not missing:
                break
            with ThreadPoolExecutor(5) as pool:
                for i,_ in enumerate(pool.map(save,missing)):
                    if i%10==9:
                        print(phase,attempt,i+1,"of",len(missing),flush=True)
        if not all("sha256" in p for p in selected):
            raise RuntimeError("Missing fixed inputs. Rerun to resume.")
        (FOLDER/(phase+".json")).write_text(json.dumps(selected),encoding="utf8")
        print(phase,"ready",len(selected),flush=True)


if __name__=="__main__":
    main()
