"""Compare batched vs sequential video probes, with fixed inputs and alternating order."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .benchmark import save
from .media import frames_for, VideoRunner
from .order_probe import END
from .paired_media import video_split
from .probe_batch import probe_batch
from .video_study import plan, replay, verify_assets


def summary(rows):
    a = np.array([r["serial_ms"] for r in rows])
    b = np.array([r["batched_ms"] for r in rows])
    return dict(clips=len(rows), max_abs_attention=max(r["max_abs_attention"] for r in rows),
                mask_changes=sum(not r["same_mask"] for r in rows),
                swap_changes=sum(not r["same_swaps"] for r in rows),
                link_changes=sum(not r["same_links"] for r in rows),
                answer_changes=sum(not r["same_answer"] for r in rows),
                logits_changes=sum(not r["same_logits"] for r in rows),
                serial_median_ms=round(float(np.median(a)),3),
                batched_median_ms=round(float(np.median(b)),3),
                paired_ratio=round(float(np.median(b/a)),5))


def serial(runner, visual, q, ref):
    rev = visual.reshape(8,64,-1).flip(0).reshape_as(visual)
    return tuple((runner.score(*q,v),runner.score(*ref,v)) for v in (visual, rev))


@torch.inference_mode()
def run(out):
    verify_assets()
    runner = VideoRunner()
    dev,_ = video_split()
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for pair in dev:
        for suffix in ("","_reverse"):
            member = pair["source"]+suffix
            frames, times = frames_for(member)
            v,_ = runner.encode(frames)
            q = runner.prompt(pair["question"]+END,times)
            ref = runner.prompt("Describe this video.",times)
            probes = [serial,probe_batch]
            if not rows:
                for f in probes:
                    f(runner,v,q,ref)
            row = dict(member=member,serial_ms=[],batched_ms=[])
            outputs = {}
            for trial in range(3):
                for i in ((0,1) if (len(rows)+trial)%2==0 else (1,0)):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    outputs[i] = probes[i](runner,v,q,ref)
                    torch.cuda.synchronize()
                    row[("serial_ms","batched_ms")[i]].append(round((time.perf_counter()-start)*1000,4))
            diff = float(np.max(np.abs(np.asarray(outputs[0])-np.asarray(outputs[1]))))
            a,b = [plan("dual",v,*outputs[i]) for i in (0,1)]
            preds = [replay(runner,q[0],v,c,pair["choices"],False) for c in (a,b)]
            row.update(max_abs_attention=diff, same_mask=a.kept==b.kept, same_swaps=a.swaps==b.swaps,
                       same_links=a.links==b.links, same_answer=preds[0][0]==preds[1][0],
                       same_logits=preds[0][1]==preds[1][1])
            rows.append(row)
            save(out/"records.json",rows)
        print(summary(rows),flush=True)
    save(out/"summary.json", summary(rows))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("runs/probe-speed"))
    run(p.parse_args().out)
