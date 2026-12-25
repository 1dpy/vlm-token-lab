"""Exploratory audit of letterboxed patches. Coordinates never enter inference."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

from .get_video import DATA


def frame_coverage(width, height):
    # A constant mask goes through exactly the same resize and centering
    # as the 512px model input. Areas are measured before the vision encoder.
    mask = ImageOps.pad(Image.new("L", (width, height), 1), (512, 512), color=0)
    return np.asarray(mask).reshape(8,64,8,64).mean((1,3)).reshape(64)


def geometry(sources):
    import av
    sizes = {}
    with ZipFile(DATA/"tempcompass_videos.zip") as archive:
        for key in sources:
            for suffix in ("","_reverse"):
                name = key+suffix
                with av.open(BytesIO(archive.read(f"videos/{name}.mp4"))) as video:
                    frame = next(video.decode(video=0))
                    sizes[name] = [frame.width, frame.height]
    return sizes


def summarize(pairs, sizes):
    stats = {}
    for p in pairs:
        for j,row in enumerate(p["rows"]):
            size = sizes[p["source"]+("_reverse" if j else "")]
            area = np.tile(frame_coverage(*size), 8)
            for m,r in row["modes"].items():
                acc = stats.setdefault(m, dict(selected=0, padding=0, padding_area=0.,
                                                rescued=0, blank_rescued=0, merged=0, blank_merged=0))
                idx = list(range(512)) if m == "full" else r["kept"]
                acc["selected"] += len(idx)
                acc["padding"] += int((area[idx]==0).sum())
                acc["padding_area"] += float((1-area[idx]).sum())
                for _,v,_ in r["swaps"]:
                    acc["rescued"] += 1
                    acc["blank_rescued"] += int(area[v]==0)
                for u,_,_ in r["links"]:
                    acc["merged"] += 1
                    acc["blank_merged"] += int(area[u]==0)
    for counts in stats.values():
        counts["padding_pct"] = round(100*counts["padding"]/counts["selected"], 4)
        counts["padding_area_pct"] = round(100*counts["padding_area"]/counts["selected"], 4)
    return stats


def export(folder):
    from .video_results import read
    design,pairs,_ = read(folder)
    sizes = geometry(design["sources"])
    stats = summarize(pairs, sizes)
    (folder/"geometry.json").write_text(json.dumps(dict(sizes=sizes, methods=stats), indent=2)+"\n",
                                        encoding="utf8")
    for name in ("full", "single", "joint", "dual_single", "dual"):
        print(name, stats[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    export(parser.parse_args().folder)
