"""New, disjoint Action Localization study. Never pass interval labels to selectors."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .get_moments import ROOT
from .question_frames import Matcher, phrase, choose, quarter_anchors, movement, POOL, BUDGET

WORK = Path("runs/moments")
SEED = "vlm-lab-19"
MODES = ("uniform", "question")


def cases():
    rows = json.loads((ROOT/"action_localization.json").read_bytes())
    assert len(rows) == len(set(r["video"] for r in rows)) == 200
    key = lambda i: hashlib.sha256((SEED+rows[i]["video"]).encode()).digest()
    dev = set()
    for label in sorted(set(r["answer"] for r in rows)):
        indices = sorted((i for i,r in enumerate(rows) if r["answer"]==label), key=key)
        assert len(indices)==50
        dev.update(indices[:10])
    for subset in (dev, set(range(len(rows)))-dev):
        ids = sorted(subset, key=key)
        for pos, idx in enumerate(ids):
            r = rows[idx]
            r["split"] = "dev" if idx in dev else "test"
            r["row"] = idx
            r["negative"] = ids[(pos+1)%len(ids)]
    return rows


def read_window(row):
    """Respect the supplied MVBench input window, independently of the target interval."""
    import av
    with ZipFile(ROOT/"sta.zip") as archive:
        binary = archive.read("sta/sta_video/"+row["video"])
    start, stop = row["start"], row["end"]
    grid = np.linspace(start, stop, POOL)
    frames, times = [], []
    with av.open(BytesIO(binary)) as movie:
        stream = movie.streams.video[0]
        stream.thread_count = 2
        movie.seek(int(start/stream.time_base), stream=stream, backward=True)
        prev = None
        for frame in movie.decode(stream):
            if frame.time is None or frame.time < start-1.e-6:
                continue
            if frame.time >= stop:
                break
            while len(frames) < POOL and frame.time >= grid[len(frames)]:
                t = grid[len(frames)]
                pick = prev if prev is not None and t-prev.time <= frame.time-t else frame
                frames.append(pick)
                times.append(pick.time-start)
            prev = frame
        if len(frames)==POOL-1 and prev is not None:
            frames.append(prev)
            times.append(prev.time-start)
        assert len(frames)==POOL and min(np.diff(times))>0, (row["video"],times,stop-start)
        images = []
        for frame in frames:
            image = frame.to_image().convert("RGB")
            angle = getattr(frame, "rotation", 0) % 360
            if angle in (90,180,270):
                image = image.rotate(angle, expand=True)
            image.thumbnail((1024,1024))
            images.append(image)
    return times, images


def preload(rows, load):
    if not rows:
        return
    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(load, rows[0])
        for i,r in enumerate(rows):
            data = fut.result()
            if i+1 < len(rows):
                fut = pool.submit(load, rows[i+1])
            yield r,data


def cache(row):
    return WORK/(Path(row["video"]).stem+".npz")


def scan(device="cuda"):
    import torch
    torch.set_num_threads(4)
    WORK.mkdir(exist_ok=True, parents=True)
    rows = cases()
    todo = sorted([r for r in rows if not cache(r).exists()], key=lambda r:r["split"])
    if not todo:
        return
    matcher = Matcher(device)
    queries = [phrase(r["question"]) for r in rows]
    words = np.concatenate([matcher.texts(queries[i:i+32]) for i in range(0,len(rows),32)])
    for i,(r,(times,images)) in enumerate(preload(todo, read_window)):
        features = matcher.images(images)
        raw = features @ words[r["row"]]
        other = features @ words[r["negative"]]
        bg = features @ matcher.background
        change = movement(images)
        path = cache(r)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, times=times, raw=raw, other=other, bg=bg, motion=change, device=device)
        tmp.replace(path)
        if i%4==0 or i+1==len(todo):
            print("scan",i+1,len(todo),r["split"],flush=True)


def selections(features):
    def top(values):
        return sorted(np.argsort(-values, kind="stable")[:BUDGET].tolist())
    out = dict(uniform=np.linspace(0,POOL-1,BUDGET).round().astype(int).tolist(),
               motion=top(features["motion"]), semantic=top(features["raw"]),
               wrong=choose(features["other"], features["motion"])[0],
               quarter=quarter_anchors(features["raw"], features["bg"])[0],
               question=choose(features["raw"], features["motion"])[0])
    assert all(len(indices)==len(set(indices))==BUDGET for indices in out.values())
    return out


def targets(row, times):
    start = row["accurate_start"]-row["start"]
    stop = row["accurate_end"]-row["start"]
    return [i for i,t in enumerate(times) if start-1.e-5 <= t <= stop+1.e-5]


def metrics(row):
    with np.load(cache(row)) as bank:
        indices = selections(bank)
        times = bank["times"]
    hits = targets(row,times)
    return dict(row=row["row"], source=Path(row["video"]).stem, split=row["split"], other=row["negative"],
                times=np.round(times,5).tolist(), targets=hits, indices=indices,
                correct="ABCD"[row["candidates"].index(row["answer"])])


def answers():
    import torch
    from .qwen_chat import QwenChat
    torch.set_num_threads(3)
    path = WORK/"answers.jsonl"
    rows = [r for r in cases() if r["split"]=="test"]
    done = [json.loads(x)["row"] for x in path.read_bytes().splitlines()] if path.exists() else []
    assert done == [r["row"] for r in rows[:len(done)]]
    if len(done)==len(rows):
        return
    run = QwenChat()
    with torch.inference_mode(), path.open("a",encoding="utf8") as out:
        for i,(r,(times,images)) in enumerate(preload(rows[len(done):],read_window),len(done)+1):
            rec = metrics(r)
            assert np.allclose(times,rec["times"],atol=.00001)
            prompt = r["question"] + "".join("\n"+k+". "+v for k,v in zip("ABCD",r["candidates"],strict=True))
            predictions, sizes = {}, {}
            for mode in MODES:
                ids = rec["indices"][mode]
                visual = run.encode("video", [images[k] for k in ids])
                sizes[mode] = len(visual.values)
                question = prompt+"\n请根据视频只回答正确选项的英文字母。"
                args,_ = run.prepare(visual, "video", [times[k] for k in ids], question, [], "")
                seq, embed, pos = args[:3]
                hidden = run.lm(inputs_embeds=embed, position_ids=pos, use_cache=False,
                                attention_mask=torch.ones_like(seq)).last_hidden_state
                logits = run.net.lm_head(hidden[:, -1]).float()
                token = run.penalty(seq, logits).argmax(-1).item()
                text = run.proc.tokenizer.decode([token]).strip()
                predictions[mode] = text if text in list("ABCD") else None
            assert len(set(sizes.values())) == 1
            print(json.dumps(dict(**rec,tokens=sizes,predictions=predictions)),file=out,flush=True)
            print("answers",i,len(rows),flush=True)


if __name__=="__main__":
    import sys
    if sys.argv[1:] == ["scan"]:
        scan()
    elif sys.argv[1:] == ["answers"]:
        answers()
    else:
        raise SystemExit("Use scan or answers")
