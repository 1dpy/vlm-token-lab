"""Public-only condition check gallery with a fixed, disjoint replay manifest."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from . import library_ask_data as data

ROOT = Path("runs/photo-conditions")
ALBUM = Path("data/photo-conditions")
MANIFEST = data.PUBLIC/"conditions-queries.json"
TOPICS = ("skateboard", "dog", "bus", "horse")


def select():
    reserved = {p.stem for p in data.prior(ALBUM)}
    scenes = json.loads(Path("data/gqa/val_sceneGraphs.json").read_bytes())
    groups = {}
    for t in TOPICS:
        pool = [k for k, s in scenes.items() if k not in reserved
                and any(o["name"] == t and o["w"]*o["h"] >= .012*s["width"]*s["height"]
                        for o in s["objects"].values())]
        pool.sort(key=lambda k: sha256(f"conditions-27c25a2/{t}/{k}".encode()).digest())
        assert len(pool) >= 40
        groups[t] = pool[:40]
        reserved.update(groups[t])
    return groups


def attach(lib, groups, build=False):
    data.attach(lib, groups, build, ALBUM, ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--index", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    plan = ROOT/"plan.json"
    if args.replay:
        frozen = json.loads(MANIFEST.read_bytes())["gallery"]
        members = {k:v["ids"] for k,v in frozen.items()}
    else:
        members = json.loads(plan.read_bytes()) if plan.is_file() else select()
        data.save(plan, members)
    if args.fetch:
        data.fetch(members, ALBUM)
    groups = data.screen(members, ALBUM, ROOT)
    if args.replay:
        assert groups == frozen
    print({k:len(g["ids"]) for k,g in groups.items()}, flush=True)
    if args.index:
        from .studio import Studio
        attach(Studio().library, groups, True)
