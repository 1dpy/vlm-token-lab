"""Frozen disjoint gallery for soft replies. Never index the user's media."""
import argparse
import json
from pathlib import Path

from . import library_ask_data as data

ROOT = Path("runs/photo-soft")
ALBUM = Path("data/photo-soft")
MANIFEST = data.PUBLIC/"soft-queries.json"
TOPICS = ("motorcycle", "bear", "kite", "bed", "truck", "bottle", "cow", "racket")


def attach(lib, groups, build=False):
    data.attach(lib, groups, build, ALBUM, ROOT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--index", action="store_true")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    if args.replay:
        frozen = json.loads(MANIFEST.read_bytes())["gallery"]
        members = {k:g["ids"] for k,g in frozen.items()}
    else:
        members = data.select(ALBUM, TOPICS, "soft-7fc3bec")
        data.save(ROOT/"plan.json", members)
    if args.fetch:
        data.fetch(members, ALBUM)
    groups = data.screen(members, ALBUM, ROOT)
    if args.replay:
        assert groups == frozen
    print({k:len(g["ids"]) for k,g in groups.items()}, flush=True)
    if args.index:
        from .studio import Studio
        attach(Studio().library, groups, True)
