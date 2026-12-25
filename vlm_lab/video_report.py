"""Assemble a standalone, offline comparison page with locally decoded frames."""
import argparse
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path

from PIL import ImageOps

from .media import frames_for
from .paired_media import video_split
from .results import load
from .video_results import read, summarize, signals


def thumbnail(image):
    buffer = BytesIO()
    # Match the model's padding before reducing the stored display resolution.
    box = ImageOps.pad(image.convert("RGB"), (512,512), color=(128,128,128))
    box.thumbnail((336,336))
    box.save(buffer, "JPEG", quality=78)
    return "data:image/jpeg;base64," + b64encode(buffer.getvalue()).decode("ascii")


def pictures(pair, j, cachedir):
    name = pair["source"] + ("_reverse" if j else "")
    path = cachedir / f"{name}.json"
    if path.exists():
        payload = load(path)
    else:
        images, times = frames_for(name)
        payload = {"times": times, "frames": [thumbnail(f) for f in images]}
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".part")
        temp.write_text(json.dumps(payload), encoding="utf8")
        temp.replace(path)
    if len(payload["frames"]) != 8:
        raise ValueError("Incomplete filmstrip")
    return payload


def build(folder, output, cachedir, extra=None):
    design, pairs, repeat = read(folder)
    sources = video_split()[int(design["split"] == "test")]
    stats = summarize(design, pairs, repeat, sources)
    if stats != load(folder/"summary.json"):
        raise ValueError("The supplied report disagrees with the trial records")
    if extra:
        from .video_recheck import stability
        stats["recheck"] = stability(design, pairs, repeat, load(extra/"timing.json"))
        if stats["recheck"] != load(extra/"summary.json"):
            raise ValueError("Mismatched second timing run")
    for p, src in zip(pairs, sources, strict=True):
        p["question"] = src["question"]
        for j, row in enumerate(p["rows"]):
            images = pictures(p, j, cachedir)
            if row["times"] != images["times"]:
                raise ValueError("Frame timestamp mismatch")
            row["frames"] = images["frames"]
            row["truth"] = src["labels"][j]
            first, other, _, _ = signals(row)
            row["responses"] = [first.round(5).tolist(), other.round(5).tolist()]
            del row["attention"]
            for mode in row["modes"].values():
                mode["links"] = [link[:2] for link in mode["links"]]
    payload = json.dumps({"stats":stats, "pairs":pairs}, ensure_ascii=False, separators=(",",":"))
    template = Path(__file__).with_name("video_report.html").read_text(encoding="utf8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("/*DATA*/null", payload.replace("<", r"\u003c")), encoding="utf8")
    print(output, len(pairs), "sources", output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path("examples/video-test"))
    parser.add_argument("--cache", type=Path, default=Path("runs/filmstrip-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/video-report.html"))
    parser.add_argument("--recheck", type=Path, help="Independent timing measurements on identical inputs")
    parser.add_argument("--prepare", action="store_true", help="Cache 8 thumbnails per local clip")
    args = parser.parse_args()
    if args.prepare:
        for split in video_split():
            for p in split:
                for j in range(2):
                    pictures(p, j, args.cache)
            print("cached", len(split), "pairs", flush=True)
    else:
        build(args.records, args.output, args.cache, args.recheck)
