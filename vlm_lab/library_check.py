"""Recompute the app metrics from per-query records, without indexing any media."""
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def check_records():
    data=json.loads((ROOT/"examples/library/records.json").read_bytes())
    rules=Path(__file__).with_name("library_photos.py").read_text(encoding="utf8")
    assert hashlib.sha256(rules.encode()).hexdigest()==data["photo_rule"]
    rows=data["photos"]
    hits=[r for r in rows if r["file"]]
    negatives=[r for r in rows if not r["file"]]
    assert len(set((r["gallery"],r["file"]) for r in hits))==len(hits)
    assert all(1<=r["before"]<=data["galleries"][r["gallery"]] for r in hits)
    assert all(0<=r[k][0]<=r[k][1]<=cap for r in rows
               for k,cap in (("strict",4),("balanced",8),("wide",16)))
    for group,label in [(hits,"all"),([r for r in hits if r["group"]=="complex"],"complex")]:
        print(label,len(group),"original top-1",sum(r["before"]==1 for r in group),
              "top-5",sum(r["before"]<=5 for r in group))
        for k in ["strict","balanced","wide"]:
            values=[r[k][0] for r in group]
            print(k,"top-1",values.count(1),"top-5",sum(1<=v<=5 for v in values),
                  "retained",sum(v>0 for v in values),"mean candidates",
                  round(statistics.mean(r[k][1] for r in group),2))
    print("empty on likely absent",len(negatives),
          {k:sum(not r[k][1] for r in negatives) for k in ("strict","balanced","wide")})
    print("warm album median ms",statistics.median(r["ms"] for r in hits))
    print("changes at rank 1",
          sum(r["before"]>1 and r["balanced"][0]==1 for r in hits),
          sum(r["before"]==1 and r["balanced"][0]!=1 for r in hits))
    timed=data["timed"]
    for r in timed:
        for k in ("visual","words"):
            assert r[k]["inside"]==(r["start"]<=r[k]["t"]<r["end"])
    for k in ("visual","words"):
        print(k, sum(r[k]["inside"] for r in timed),"/",len(timed),
              "median ms",statistics.median(r[k]["ms"] for r in timed))
    for source in sorted({r["label"] for r in timed}):
        subset=[r for r in timed if r["label"]==source]
        print(source,sum(r["words"]["inside"] and r["words"]["source"]==source for r in subset),
              "/",len(subset))


if __name__=="__main__":
    check_records()
