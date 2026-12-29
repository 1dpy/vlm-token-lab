"""Additional decoded-frame similarity audit. No labels, pixels or vectors exported."""
from hashlib import sha256
from io import BytesIO
import json
import numpy as np

from .bridge_data import DATA, PUBLIC as OLD, TASKS
from .semantic_data import OUT, rows


def signature(blob,row):
    import av
    from PIL import Image
    with av.open(BytesIO(blob)) as movie:
        stream = movie.streams.video[0]
        stream.thread_count = 2
        start = row.get("start",0.)
        end = row.get("end",stream.duration*float(stream.time_base))
        views = []
        targets = start+(end-start)*np.array([.1,.5,.9])
        if start:
            movie.seek(int(start/stream.time_base),stream=stream,backward=True)
        for frame in movie.decode(stream):
            if frame.time is None or frame.time<start or frame.time>=end:
                continue
            last = frame
            while len(views)<3 and frame.time>=targets[len(views)]:
                views.append(frame)
            if len(views)==3:
                break
        if len(views)<3:
            views.extend([last]*(3-len(views)))
        return np.stack([np.asarray(f.to_image().resize((16,16),Image.Resampling.BOX),float)
                         for f in views])


def collect():
    from .bridge_study import clip
    old = [json.loads(s) for s in (OLD/"scores.jsonl").read_bytes().splitlines()]
    for t,n in zip(TASKS,(96,96,32)):
        data = json.loads((DATA/(t+".json")).read_bytes())
        for rec in [r for r in old if r["task"]==t][:n]:
            row = data[rec["idx"]]
            yield rec["sha"],row,lambda row=row,t=t:clip(t,row)
    for t,i,k,p,row in rows():
        yield sha256(p.read_bytes()).hexdigest(),row,p.read_bytes


def main():
    cache = OUT/"overlap"
    cache.mkdir(exist_ok=True,parents=True)
    keys,arrays = [],[]
    for n,(digest,row,read) in enumerate(collect(),1):
        where = cache/(digest+".npy")
        if not where.is_file():
            raw = read()
            if sha256(raw).hexdigest()!=digest:
                raise ValueError("Source changed")
            np.save(where,signature(raw,row))
        keys.append(digest)
        arrays.append(np.load(where))
        if n%50==0:
            print(n,flush=True)
    if len(set(keys))!=766:
        raise ValueError("Unexpected overlap")
    refs = np.stack(arrays[:224]).astype(np.float32)
    same = {}
    for key,query in zip(keys[224:],arrays[224:]):
        q = query.astype(np.float32)
        distances = np.array([np.abs(refs-a).mean(axis=(2,3,4)).max(axis=1) for a in (q,q[::-1])])
        d,j = np.unravel_index(np.argmin(distances),distances.shape)
        same[key] = [keys[j],int(d),round(float(distances[d,j]),5)]
    (OUT/"overlap.json").write_text(json.dumps(same,sort_keys=True,indent=1)+"\n","utf8")
    print(len(same),"minimum RGB difference",min(v[2] for v in same.values()))


if __name__=="__main__":
    main()
