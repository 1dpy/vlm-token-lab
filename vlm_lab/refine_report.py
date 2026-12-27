"""Self-contained, offline experiment 14 viewer. No models or original media needed."""
from pathlib import Path
import argparse
import json
from .refine_results import ARCHIVE, read


def build(out):
    d = read(ARCHIVE/"summary.json")
    for key in ("image","hold"):
        rows = read(ARCHIVE/key/"records.json.gz")
        old = rows if key=="hold" else read(Path("examples/gqa/records.json"))
        loc = set(read(ARCHIVE/key/"position_ids.json"))
        records = []
        for p,q in zip(rows,old,strict=True):
            for x,y in zip(p["rows"],q["rows"],strict=True):
                v = dict(**y["results"])
                v.update(x["results"])
                records.append([x["qid"],p["image"],int(x["qid"] in loc),v["late"]["count"],
                                *[[v[m]["prediction"],v[m]["correct"]] for m in ("full","fusion","late")]])
        d[key]["rows"] = records
    d["video"]["rows"] = [{k:r[k] for k in ("source","trial","mode","prepare","mix","answer","ms","k","pred")}
                           for r in read(ARCHIVE/"local/timing.json")]
    text = Path(__file__).with_name("refine.html").read_text(encoding="utf8")
    out.parent.mkdir(exist_ok=True,parents=True)
    payload = json.dumps(d,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    out.write_text(text.replace("/*RECORDS*/null",payload),encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=Path("runs/refine-report.html"))
    build(parser.parse_args().output)
