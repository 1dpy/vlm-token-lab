"""Create an offline image and video evidence viewer from local benchmark assets."""
import argparse
import json
from pathlib import Path
from .demo import picture
from .paired_media import examples, report


def build(records, output):
    payload = []
    rows = json.loads((records/"records.json").read_text(encoding="utf8"))
    assert report(rows) == json.loads((records/"summary.json").read_text())
    for r, example in zip(rows, examples(len(rows)//4), strict=True):
        typ, source, index, name, imgs, stamps, question, _, truth = example
        assert r["media"] == typ and r["source"] == source and r["member"] == name
        assert r["timestamp"] == stamps and r["index"] == index
        r.update(photos=[picture(im) for im in imgs], question=question.split(" Answer with one word.")[0]
                 .split("\nAnswer with the letter only.")[0], truth=truth)
        payload.append(r)
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_name("media.html").read_text(encoding="utf8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("/*DATA*/null", data), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=Path("runs/guard-dev"))
    p.add_argument("--output", type=Path, default=Path("runs/evidence.html"))
    args = p.parse_args()
    build(args.records, args.output)
