"""Build a standalone local comparison, including the GQA pictures and question text."""
import base64
import json
from pathlib import Path

import pyarrow.parquet as pq

from .chat_results import (EX, overlap, photo_summary, read_records, validate_sources,
                           video_summary)


def render(folder=EX):
    videos, photos = read_records(folder)
    validate_sources(videos, photos)
    summary = dict(video=video_summary(videos), location=photo_summary(photos))
    assert summary == json.loads((folder/"study-summary.json").read_bytes())
    items = pq.read_table("data/tempcompass/test-00000-of-00001.parquet").to_pylist()
    for clip in videos:
        for row in clip["rows"]:
            row["question"] = items[row["row"]]["question"]
    pictures = {}
    for row in photos:
        key = row["image"]
        if key not in pictures:
            data = (Path("data/gqa")/(key+".jpg")).read_bytes()
            pictures[key] = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
        row["ious"] = overlap(row)
    payload = dict(summary=summary, photos=photos, videos=videos, pictures=pictures)
    template = Path(__file__).with_name("chat_report.html").read_text(encoding="utf8")
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    destination = Path("runs/17 自适应选帧与物体定位.html")
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(template.replace("/*STUDY*/null", encoded), encoding="utf8")
    print(destination, destination.stat().st_size)


if __name__ == "__main__":
    render()
