"""Render the audited latency explorer as one local file. No media files required."""
import argparse
import json
from pathlib import Path

from .replay_results import ROOT,audit,load,summarize


def build(output,root=ROOT):
    phases={}
    for phase in ("dev","fresh","revisit"):
        config,items,times=load(root/phase)
        audit(config,items,times)
        phases[phase]=summarize(items,times)
        if phase=="fresh":
            timings=times
            gpu=config["gpu"]
    obj=dict(phases=phases,times=timings,gpu=gpu)
    template=Path(__file__).with_name("replay.html").read_text(encoding="utf8")
    data=json.dumps(obj,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(template.replace("/*REPORT*/null",data),encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=Path("runs/replay-report.html"))
    args=cli.parse_args()
    build(args.output)
