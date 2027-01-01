"""Independent gallery for the optional second batch. Run from the repository root."""
import argparse
import hashlib
import json
from pathlib import Path

from .library_rerank_data import OLD, GALLERIES, PUBLIC, fingerprint
from .library import Index

ROOT = Path("runs/album-expand")
FOLDERS = ("gqa/actions", "gqa/actions-check", "gqa/attribute", "gqa/detail",
           "gqa/final", "gqa/fusion", "gqa/refine", "r27/image")
PRIOR = OLD + GALLERIES["A"] + GALLERIES["B"]
MANIFEST = PUBLIC/"expand-queries.json"


def select():
    seen, hashes, pixels = set(), set(), []
    audit = {}
    for folder in PRIOR + FOLDERS:
        files = sorted((Path("data")/folder).glob("*.jpg"))
        if not files:
            raise FileNotFoundError(folder)
        kept = []
        excluded = dict(id=0,sha=0,near=0)
        for f in files:
            sha = hashlib.sha256(f.read_bytes()).hexdigest()
            ph = fingerprint(f)
            if folder in FOLDERS:
                reason = ("id" if f.name in seen else "sha" if sha in hashes else
                          "near" if any((ph ^ h).bit_count()<7 for h in pixels) else "")
                if reason:
                    excluded[reason] += 1
                    continue
                kept.append((f.name,sha))
            seen.add(f.name)
            hashes.add(sha)
            pixels.append(ph)
        if folder in FOLDERS:
            kept.sort(key=lambda r:hashlib.sha256(("expand-5374a08-"+r[0]).encode()).digest())
            assert len(kept)>=12
            audit[folder]=dict(names=[r[0] for r in kept],size=len(kept),excluded=excluded,
                               fingerprint=hashlib.sha256(json.dumps(kept).encode()).hexdigest())
    return audit


def selection():
    ROOT.mkdir(exist_ok=True,parents=True)
    path=ROOT/"gallery.json"
    if not path.exists():
        data=select()
        path.write_text(json.dumps(data),encoding="utf8")
    return json.loads(path.read_bytes())


class Gallery(Index):
    def __init__(self,selection):
        super().__init__(ROOT/"index")
        self.allowed={Path(k).name:set(selection[k]["names"]) for k in FOLDERS}
        self.view=None

    def banks(self):
        if self.view is None:
            view=[]
            for key,title,kind,d,ids,names,times,vectors in super().banks():
                keep=[i for i,n in enumerate(names) if n in self.allowed[title]]
                view.append((key,title,kind,d,*[tuple(x[i] for i in keep) for x in (ids,names,times)],
                             vectors[keep]))
            kept=[n for b in view for n in b[5]]
            assert len(kept)==len(set(kept))==sum(map(len,self.allowed.values()))
            self.view=view
        return self.view


def index_for(lib,selection,prepare=False):
    idx=lib.index=Gallery(selection)
    if prepare:
        for folder in FOLDERS:
            print(folder,idx.build("album",Path("data",folder),lib.encoder,lib.stop,lambda **kw:None),flush=True)
    idx.banks()
    return idx


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare",action="store_true")
    args=ap.parse_args()
    audit=selection()
    for key,r in audit.items():
        print(key,r["size"],r["excluded"])
    if args.prepare:
        from .studio import Studio
        index_for(Studio().library,audit,True)


if __name__=="__main__":
    main()
