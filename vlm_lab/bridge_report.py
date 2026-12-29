"""Build a self-contained interactive R23 report from verified numeric records."""
import argparse
import json
from pathlib import Path
from .bridge_results import compute, load, PUBLIC


def generate(dest):
    config = load(PUBLIC/"design.json")
    rows = [json.loads(line) for line in (PUBLIC/"scores.jsonl").read_bytes().splitlines()]
    trials = load(PUBLIC/"latency.json")
    data = compute(config,rows,trials)
    if data != load(PUBLIC/"summary.json"):
        raise ValueError("Inconsistent report")
    # The display uses numeric data only. No images, prompts or answer strings.
    table = [dict(task=r["task"],idx=r["idx"],scores=r["scores"],anchors=r["anchors"],
                  times=r["times"],answer=r["answer"],error=r["error"]) for r in rows]
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    payload = json.dumps([data,table,trials],separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(template.replace("/*ARCHIVE*/null",payload),encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("runs/23 四帧编码与逐格补全.html"))
    generate(parser.parse_args().out)
