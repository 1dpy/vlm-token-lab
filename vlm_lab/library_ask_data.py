"""Independent held-out public album. No model or user library is changed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from .library_rerank_data import PUBLIC, fingerprint
from .library_rerank_eval import AuditIndex

ROOT = Path("runs/photo-ask")
ALBUM = Path("data/photo-ask")
TOPICS = ("bus", "cat", "horse", "bench", "boat", "clock", "laptop", "bird")
MANIFEST = PUBLIC / "ask-queries.json"


def prior(album=ALBUM):
    return [p for p in sorted(Path("data").rglob("*.jpg"))
            if p.stem.isdigit() and p.parent != album]


def select(album=ALBUM, topics=TOPICS, seed='ask-2f28731'):
    graphs = json.loads(Path("data/gqa/val_sceneGraphs.json").read_bytes())
    reserved = {p.stem for p in prior(album)}
    members = {}
    for topic in topics:
        matches = [k for k, g in graphs.items() if k not in reserved
                   and any(o["name"] == topic for o in g["objects"].values())]
        matches.sort(key=lambda k:sha256(f"{seed}/{topic}/{k}".encode()).digest())
        assert len(matches) >= 48
        members[topic] = matches[:48]
        reserved.update(members[topic])
    return members


def fetch(members, album=ALBUM):
    from . import r33_data
    album.mkdir(exist_ok=True, parents=True)
    missing = [k for names in members.values() for k in names if not (album/(k+".jpg")).exists()]
    if not missing:
        return
    dest = r33_data.ROOT
    try:
        r33_data.ROOT = album
        print("New GQA images", len(missing), flush=True)
        read = r33_data.downloader()
        with ThreadPoolExecutor(max_workers=5) as pool:
            for i, _ in enumerate(pool.map(read, missing), 1):
                if i % 24 == 0 or i == len(missing):
                    print("CRC checked", i, flush=True)
    finally:
        r33_data.ROOT = dest


def save(path, value):
    if path.exists():
        assert json.loads(path.read_bytes()) == value
    else:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf8")


def screen(members, album=ALBUM, root=ROOT):
    paths = prior(album)
    hashes = [fingerprint(p) for p in paths]
    seen = {sha256(p.read_bytes()).hexdigest() for p in paths}
    known = {p.stem for p in paths}
    print("Prior unique IDs", len(known), flush=True)
    groups = {}
    for topic, ids in members.items():
        kept = []
        for name in ids:
            path = album/(name+".jpg")
            digest = sha256(path.read_bytes()).hexdigest()
            ph = fingerprint(path)
            if name in known or digest in seen or any((h ^ ph).bit_count() < 7 for h in hashes):
                continue
            kept.append((name, digest))
            known.add(name)
            seen.add(digest)
            hashes.append(ph)
        assert len(kept) >= 32
        groups[topic] = dict(ids=[k for k, _ in kept], fingerprint=sha256(json.dumps(kept).encode()).hexdigest())
    save(root/"gallery.json", groups)
    return groups


def attach(lib, groups, build=False, album=ALBUM, root=ROOT):
    names = {n+".jpg" for g in groups.values() for n in g["ids"]}
    assert len(names) == sum(len(g["ids"]) for g in groups.values())
    lib.index = AuditIndex(root/"index", names)
    if build:
        print(lib.index.build("album", album, lib.encoder, lib.stop, lambda **kw:None), flush=True)
    lib.index.banks()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--index", action="store_true")
    ap.add_argument("--replay", action="store_true", help="Use the published IDs in a fresh checkout")
    args = ap.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    if args.replay:
        frozen = json.loads(MANIFEST.read_bytes())["gallery"]
        members = {k:g["ids"] for k,g in frozen.items()}
    else:
        members = select()
        save(ROOT/"plan.json", members)
    if args.fetch:
        fetch(members)
    groups = screen(members)
    if args.replay:
        assert groups == frozen
    print({k:len(g["ids"]) for k,g in groups.items()}, flush=True)
    if args.index:
        from .studio import Studio
        attach(Studio().library, groups, True)
