"""One further transfer task. Same frozen R24 branch plus order balancing."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
from .balance import read_cycle, combine, use_text
from .bridge import preview,layout,encode_four
from .bridge_eval import four,predict
from .bridge_study import write
from .media import VideoRunner
from .order_probe import END
from .replay_runner import ReplayRunner
from .semantic import observe,compare
from .semantic_data import PUBLIC as REFERENCE
from .semantic_encoder import Encoder
from .semantic_study import decode,policy,prior
from .state_data import DIGEST, OUT, rows
from .temporal_data import fingerprint

FILES = ("balance","state_study","state_data")


def experiment(runner,verifier,frames,times,stem,options,check_flip):
    spec = layout(preview(frames),times)
    a = list(spec.anchors)
    t4 = [times[j] for j in a]
    def text(opts):
        return stem+"\n"+"\n".join(f"{c}. {w}" for c,w in zip("ABC",opts,strict=True))
    full = predict(runner,runner.prompt(text(options)+END,times),runner.encode(frames)[0],"ABC",True)
    v = encode_four(runner,frames,spec)
    raw = four(runner,text(options),t4,v,"ABC")
    backward = four(runner,text(options[::-1]),t4,v,"ABC")
    cycle,rotations = read_cycle(runner,v,t4,stem,options,raw)
    images = verifier.images(frames)
    ev = observe(verifier,images,stem,options)
    enabled = use_text(options)
    balanced,answer,_ = combine(cycle,rotations,ev,times,a,enabled)
    old = compare(ev,times,a,raw)[0]
    output = dict(full=full,four=raw,flip=backward[::-1],r24=old["fused"],plain_peak=old["best"],
                  plain_average=old["mean8"],**balanced)
    flipped = None
    if check_flip:
        flipped_cycle,flipped_scores = read_cycle(runner,v,t4,stem,options[::-1],backward)
        echo = observe(verifier,images,stem,options[::-1])
        y,choice,_ = combine(flipped_cycle,flipped_scores,echo,times,a,enabled)
        flipped = dict(index=2-choice,logits=y["final"][::-1])
    return dict(scores=output,cycle=cycle,rotations=rotations,semantic=enabled,
                times=times,anchors=a,evidence=ev,choice=answer,check=flipped)


def prepare(p,r):
    for _ in range(240):
        if p.exists():
            raw = p.read_bytes()
            return sha256(raw).hexdigest(),decode(raw,r)
        time.sleep(1)
    raise FileNotFoundError(p)


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True,parents=True)
    manifest = policy()
    manifest.update(state=DIGEST, extra={n:fingerprint(Path(__file__).with_name(n+".py")) for n in FILES},
                    plan=fingerprint(Path("docs/25-protocol.md")))
    seen = prior()|{json.loads(l)["sha"] for l in (REFERENCE/"scores.jsonl").read_bytes().splitlines()}
    if len(seen)!=2202:
        raise ValueError("Incomplete history")
    write(OUT/"policy.json",manifest)
    print("prior",len(seen),flush=True)
    runner = ReplayRunner(VideoRunner())
    try:
        verifier = Encoder()
        with torch.inference_mode(), ThreadPoolExecutor(1) as pool:
            items = list(rows())
            queued = None
            for i,p,r in items:
                dest = OUT/f"clip-{i}.json"
                if dest.exists():
                    h = sha256(p.read_bytes()).hexdigest()
                    if h!=json.loads(dest.read_bytes())["sha"] or h in seen:
                        raise ValueError("Source changed")
                    seen.add(h)
                    continue
                h,call = (queued if queued else pool.submit(prepare,p,r)).result()
                queued = None
                if h in seen:
                    raise ValueError(("Duplicate",i))
                seen.add(h)
                if i+1<len(items) and not (OUT/f"clip-{i+1}.json").exists():
                    queued = pool.submit(prepare,*items[i+1][1:])
                rec = experiment(runner,verifier,*call,r["question"],r["candidates"],i%10==0)
                rec.update(idx=i,sha=h,answer=r["candidates"].index(r["answer"]))
                write(dest,rec)
                if (i+1)%10==0:
                    print(i+1,"/ 200",flush=True)
    finally:
        runner.close()


if __name__=="__main__":
    main()
