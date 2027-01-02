"""Select a single public photo gallery before looking at retrieval scores."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from . import library_ask_data as data

ROOT = Path("runs/photo-region")
ALBUM = Path("data/photo-region")
MANIFEST = data.PUBLIC / "region-queries.json"
TOPICS = dict(top="shirt jacket jersey coat sweater hoodie",
              bottom="pants shorts jeans", vehicle="bus car train truck",
              gear="hat cap helmet bag backpack umbrella")
COLORS = "red blue yellow green black white orange pink".split()


def select():
    reserved = {p.stem for p in data.prior(ALBUM)}
    graphs = json.loads(Path("data/gqa/val_sceneGraphs.json").read_bytes())
    result = {}
    for topic, names in TOPICS.items():
        bags = {c: set() for c in COLORS}
        for key, scene in graphs.items():
            if key in reserved:
                continue
            for obj in scene["objects"].values():
                if (obj["name"] in names.split() and
                        obj["w"]*obj["h"] >= .014*scene["width"]*scene["height"]):
                    for color in set(obj["attributes"]) & set(COLORS):
                        bags[color].add(key)
        ordered = {c: sorted(bag, key=lambda k: sha256(
            f"region-27c25a2/{topic}/{c}/{k}".encode()).digest()) for c, bag in bags.items()}
        chosen = result[topic] = []
        while len(chosen) < 48:
            before = len(chosen)
            for ids in ordered.values():
                key = next((i for i in ids if i not in reserved), None)
                if key:
                    chosen.append(key)
                    reserved.add(key)
                    if len(chosen) == 48:
                        break
            assert len(chosen) > before
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true", help="Fetch missing GQA archive members only")
    ap.add_argument("--replay", action="store_true", help="Use the published photo IDs")
    args = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    plan = ROOT / "plan.json"
    if args.replay:
        frozen = json.loads(MANIFEST.read_bytes())["gallery"]
        members = {k: v["ids"] for k, v in frozen.items()}
    else:
        members = json.loads(plan.read_bytes()) if plan.exists() else select()
        data.save(plan, members)
    if args.fetch:
        data.fetch(members, ALBUM)
    groups = data.screen(members, ALBUM, ROOT)
    if args.replay:
        assert groups == frozen
    print({k: len(g["ids"]) for k, g in groups.items()})
