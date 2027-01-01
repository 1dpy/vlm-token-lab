"""Select a separate gallery, excluding all previous photo application folders."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from . import library
from .library_expand_data import PRIOR, FOLDERS
from .library_rerank_data import PUBLIC, fingerprint

DATA = Path("data/gqa")
ROOT = Path("runs/album-abstain")
MANIFEST = PUBLIC/"abstain-queries.json"


def gallery():
    ROOT.mkdir(exist_ok=True,parents=True)
    record=ROOT/"gallery.json"
    if record.exists():
        return json.loads(record.read_bytes())
    names,hashes,phashes=set(),set(),[]
    kept=[]
    excluded=dict(id=0,sha=0,near=0)
    for folder in PRIOR+FOLDERS+("gqa",):
        files=sorted(Path("data",folder).glob("*.jpg"))
        if not files:
            raise FileNotFoundError(folder)
        for image in files:
            name=image.name
            digest=sha256(image.read_bytes()).hexdigest()
            ph=fingerprint(image)
            if folder=="gqa":
                why=("id" if name in names else "sha" if digest in hashes else
                     "near" if any((h^ph).bit_count()<7 for h in phashes) else "")
                if why:
                    excluded[why]+=1
                    continue
                kept.append((name,digest))
            names.add(name)
            hashes.add(digest)
            phashes.append(ph)
    kept.sort(key=lambda x:sha256(("reject-a50b62b-"+x[0]).encode()).digest())
    assert len(kept)>=112
    cfg=dict(size=len(kept),excluded=excluded,
             fingerprint=sha256(json.dumps(kept).encode()).hexdigest(),names=[n for n,h in kept])
    record.write_text(json.dumps(cfg),encoding="utf8")
    return cfg


def attach(lib,cfg,prepare=False):
    index=lib.index=library.Index(ROOT/"index")
    if prepare:
        # Only top-level photographs, never the older nested GQA sets.
        files=[(name,library.regular(DATA/name)) for name in sorted(cfg["names"])]
        with patch.object(library,"photos",return_value=files):
            print(index.build("album",DATA,lib.encoder,lib.stop,lambda **kw:None))
    assert sorted(n for b in index.banks() for n in b[5])==sorted(cfg["names"])
    return index


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    cfg=gallery()
    print(cfg["size"],cfg["excluded"],flush=True)
    if parser.parse_args().prepare:
        from .studio import Studio
        attach(Studio().library,cfg,True)
