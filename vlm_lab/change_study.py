"""R26. One locked run per video, with a separate paired timing check."""
from hashlib import sha256
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch

from .bridge import encode_four,layout,preview
from .bridge_eval import four,predict
from .bridge_study import write
from .change_data import OUT,PUBLIC,META,GROUPS,SIZE,sources
from .change_frames import read
from .change_gate import route,visual,decide,probes
from .change_track import track
from .media import VideoRunner
from .order_probe import END
from .replay_runner import ReplayRunner
from .semantic import observe,compare
from .semantic_encoder import Encoder
from .semantic_study import policy,prior
from .temporal_data import fingerprint

FOLDER = OUT/"test"
FILES = ("change_data","change_frames","change_gate","change_train","change_track","change_study")
TIMED = ("four","semantic","guarded")


def history():
    previous = prior()
    for rel in ("semantic","semantic/state"):
        for line in Path("examples",rel,"scores.jsonl").read_bytes().splitlines():
            previous.add(json.loads(line)["sha"])
    if len(previous)!=2402:
        raise ValueError("History mismatch")
    return previous


def prompt(q):
    options = q["options"]
    return q["question"]+"\n"+"\n".join(f"{c}. {s}" for c,s in zip("ABC",options,strict=True))


def infer(runner,enc,frames,times,questions):
    spec = layout(preview(frames),times)
    a = list(spec.anchors)
    t4 = [times[i] for i in a]
    v = encode_four(runner,frames,spec)
    full = runner.encode(frames)[0]
    maps = enc.images(frames)
    subset = motion = None
    answers = []
    for q in questions:
        text = prompt(q)
        b = four(runner,text,t4,v,"ABC")
        ref = predict(runner,runner.prompt(text+END,times),full,"ABC",True)
        stem,opts = q["question"],q["options"]
        legacy = observe(enc,maps,stem,opts)
        score = compare(legacy,times,a,b)[0]
        rule = route(stem,opts)
        ev = None
        if rule["path"] in ("device","light"):
            if motion is None:
                motion = track(frames)
            ev = motion
        elif rule["path"]=="visual":
            if subset is None:
                subset = enc.images([frames[i] for i in a])
            ev = visual(enc,subset,opts)
        decision = decide(rule,b,ev)
        result = dict(four=b,full=ref,legacy=score["fused"],peak=score["best"],
                      guarded=decision["final"],proposal=decision["proposal"],
                      no_track=b if rule["path"] in ("device","light") else decision["final"])
        answers.append(dict(rule=rule,reason=decision["reason"],scores=result,
                            legacy=legacy,evidence=ev))
    return answers,a


def timing(runner,data):
    from .studio_engine import run_video
    for j,(index,(_,key,_,qs)) in enumerate(data):
        path = FOLDER/f"time-{j}.json"
        if path.exists():
            continue
        saved = json.loads((FOLDER/f"video-{index}.json").read_bytes())
        frames,times,_,digest = read(OUT/"new"/(key+".npz"))
        if digest!=saved["frames"]:
            raise ValueError("Different frames")
        text = prompt(qs[0])
        # No media result is shared across calls. Balance warm runs with a Latin square.
        trial = []
        for k in range(4):
            offset = (j+k)%3
            row = {}
            for method in TIMED[offset:]+TIMED[:offset]:
                torch.cuda.synchronize()
                start = time.perf_counter()
                out = run_video(runner,frames,times,text,"ABC",method+"_only",{})
                torch.cuda.synchronize()
                dt = (time.perf_counter()-start)*1000
                target = saved["answers"][0]["scores"]["legacy" if method=="semantic" else method]
                if (out["four"]["anchors"]!=saved["anchors"] or len(out["kept"])!=176
                        or not np.allclose(out["scores"][1],target,atol=1.e-7,rtol=0)):
                    raise ValueError(("Different live result",index,method))
                row[method] = round(dt,3)
            if k:
                trial.append(row)
        write(path,dict(index=index,rounds=trial))
        print("timed",j+1,flush=True)


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    FOLDER.mkdir(exist_ok=True,parents=True)
    data = list(sources())
    manifest = policy()
    manifest.update(dataset=META,cv2=cv2.__version__,
                    changes={n:fingerprint(Path(__file__).with_name(n+".py")) for n in FILES},
                    train=fingerprint(PUBLIC/"train.json"),
                    plan=fingerprint(Path("docs/26-protocol.md")))
    write(FOLDER/"policy.json",manifest)
    old = history()
    probes()
    print("prior",len(old),"new",len(data),flush=True)
    hashes = set()
    runner = ReplayRunner(VideoRunner())
    try:
        runner.original.semantic_encoder = enc = Encoder()
        with torch.inference_mode():
            for i,(group,key,p,qs) in enumerate(data):
                dest = FOLDER/f"video-{i}.json"
                cache = OUT/"new"/(key+".npz")
                for _ in range(900):
                    if cache.is_file():
                        break
                    time.sleep(1)
                frames,times,h,signature = read(cache)
                if sha256(p.read_bytes()).hexdigest()!=h or h in old or signature in hashes:
                    raise ValueError(("Duplicate or corrupt video",i))
                old.add(h)
                hashes.add(signature)
                if dest.exists():
                    result = json.loads(dest.read_bytes())
                    if (result["sha"],result["frames"],result["group"])!=(h,signature,group):
                        raise ValueError("Changed sample")
                    continue
                items = [dict(question=r["question"],options=r["options"]) for r in qs]
                answers,anchors = infer(runner,enc,frames,times,items)
                for r,q in zip(answers,qs,strict=True):
                    r.update(label=q["answer_id"],qid=q["id"])
                write(dest,dict(index=i,group=group,sha=h,frames=signature,times=times,
                                anchors=anchors,answers=answers))
                if (i+1)%8==0:
                    print(i+1,"/",len(data),flush=True)
            # Two sources per group. Each call measures one question.
            timing(runner,[(i,d) for i,d in enumerate(data) if i%SIZE<2])
    finally:
        runner.close()


if __name__=="__main__":
    main()
