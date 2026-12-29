"""Resume the same R25 trial with bounded parallel CPU decoding for 1080p sources."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import torch

from .state_study import (FILES,policy,prior,REFERENCE,OUT,rows,DIGEST,write,fingerprint,
                         ReplayRunner,VideoRunner,Encoder,prepare,experiment)
from .download import checksum


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True,parents=True)
    manifest = policy()
    manifest.update(state=DIGEST,extra={n:fingerprint(Path(__file__).with_name(n+".py")) for n in FILES},
                    plan=fingerprint(Path("docs/25-protocol.md")))
    write(OUT/"policy.json",manifest)
    seen = prior()|{json.loads(l)["sha"] for l in (REFERENCE/"scores.jsonl").read_bytes().splitlines()}
    if len(seen)!=2202:
        raise ValueError("Incomplete history")
    todo = []
    for i,p,r in rows():
        dest = OUT/f"clip-{i}.json"
        if dest.exists():
            h = checksum(p)
            if h!=json.loads(dest.read_bytes())["sha"] or h in seen:
                raise ValueError("Changed video")
            seen.add(h)
        else:
            todo.append((i,p,r,dest))
    print("remaining",len(todo),flush=True)
    runner = ReplayRunner(VideoRunner())
    try:
        with torch.inference_mode(), ThreadPoolExecutor(6) as pool:
            queue = [pool.submit(prepare,p,r) for _,p,r,_ in todo[:9]]
            verifier = Encoder()
            for j,(i,p,r,dest) in enumerate(todo):
                start = time.perf_counter()
                h,call = queue.pop(0).result()
                if h in seen:
                    raise ValueError("Duplicate video")
                seen.add(h)
                if j+9<len(todo):
                    queue.append(pool.submit(prepare,*todo[j+9][1:3]))
                ready = time.perf_counter()
                rec = experiment(runner,verifier,*call,r["question"],r["candidates"],i%10==0)
                rec.update(idx=i,sha=h,answer=r["candidates"].index(r["answer"]))
                write(dest,rec)
                print(i+1,"/ 200",round(ready-start,2),round(time.perf_counter()-ready,2),flush=True)
    finally:
        runner.close()


if __name__=="__main__":
    main()
