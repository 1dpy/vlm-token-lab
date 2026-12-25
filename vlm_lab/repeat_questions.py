"""Microbenchmark for repeated questions on one video, outside the held-out study."""
import argparse
from pathlib import Path
from statistics import median

from .benchmark import save
from .paired_media import video_split
from .media import frames_for
from .studio_engine import Engine


def summary(rows):
    return dict(clips=len(rows), identical=sum(r["identical"] for r in rows),
                cold_ms=round(median(r["cold_ms"] for r in rows),3),
                repeat_ms=round(median(r["repeat_ms"] for r in rows),3),
                paired_ratio=round(median(r["repeat_ms"]/r["cold_ms"] for r in rows),5))


def run(folder):
    engine = Engine()
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,source in enumerate(video_split()[0]):
        for j,suffix in enumerate(("","_reverse")):
            name = source["source"]+suffix
            frames,times = frames_for(name)
            def ask(q,choices,reuse):
                return engine.predict("video",frames,times,q,choices,"dual",name,reuse)
            results={}
            # Install the same file with a DIFFERENT prompt before every warm trial.
            for flag in ((False,True) if (i+j)%2==0 else (True,False)):
                if flag:
                    ask("How many people appear?\nA. None\nB. One or more","AB",True)
                elif not rows:
                    ask(source["question"],source["choices"],False)
                results[flag] = ask(source["question"],source["choices"],flag)
            a,b = results[False],results[True]
            if a["cache_hit"] or not b["cache_hit"]:
                raise RuntimeError("Cache state mismatch")
            same = all(a[k]==b[k] for k in ("original","compressed","scores","kept","swaps","links"))
            rows.append(dict(member=name,identical=same,cold_ms=a["compact_ms"],repeat_ms=b["compact_ms"],
                             cold_full_ms=a["full_ms"],repeat_full_ms=b["full_ms"]))
        print(summary(rows),flush=True)
    save(folder/"records.json",rows)
    save(folder/"summary.json",summary(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("runs/repeat-questions"))
    run(p.parse_args().out)
