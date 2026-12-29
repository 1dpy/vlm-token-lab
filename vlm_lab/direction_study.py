"""Collect the previous studio mode on Chinese questions, with no answer options."""
import json
import hashlib
from pathlib import Path
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor

from .attribute_study import previous
from .direction_data import ROOT,OUT,records
from .studio_io import SAMPLES,decode_video
from .zh_cases import tasks
from .zh_study import SHORT

MORE="""4 从画面上看，这个男子往哪边运动？
15 篮球从哪一侧向哪一侧移动？
37 滑冰的人相对镜头怎么移动？
56 镜头往哪一侧平移？
90 太阳往哪个方向移动？
106 表针沿哪个时针方向走？
136 镜头沿哪个方向移动？
152 足球往哪边移动？
164 从观众这边看，女运动员往哪边跑？
178 海豚相对于岸边往哪个方向游？
210 这个人沿哪个方向移动？
295 镜头与被拍摄对象之间的距离怎么变化？
309 以他自己为准，男子跳向哪一侧？
360 镜头往哪一侧平移？
468 斑马从画面哪一侧移向哪一侧？
491 车子往哪边拐弯？
497 从镜头看，最近的机械臂往哪边移动？
515 充电枪相对于车身往哪边移动？
668 扫地机器人往画面哪一侧走？
1370 从镜头看，装甲车往哪边开？
1394 镜头相对这个女孩怎么移动？
1454 披萨面团沿哪个时针方向旋转？"""


def natural():
    import pyarrow.parquet as pq
    data=pq.read_table("data/tempcompass/test-00000-of-00001.parquet",columns=["dim","video_id"]).to_pylist()
    used={r["source"] for r in tasks()+tasks(True) if r["group"]=="direction"}
    first={}
    for i,r in enumerate(data):
        if r["dim"]=="direction":
            first.setdefault(r["video_id"],i)
    more={int(x.split()[0]):x.split(" ",1)[1] for x in MORE.splitlines()}
    assert set(more)=={i for k,i in first.items() if k.isdecimal() and k not in used}
    result=[]
    for i,q in more.items():
        key=data[i]["video_id"]
        for suffix in ("","_reverse"):
            if key+suffix in first:
                result.append(dict(code=str(i)+("r" if suffix else ""),source=key,
                    video=key+suffix+".mp4",q=q,split="natural"))
    assert len(result)==41
    return result


def jobs():
    return [dict(code="s"+str(v["key"]),video=v["video"],q=v["q"],split=v["split"]) for v in records()]+natural()


def read_clip(row):
    if row["split"]=="natural":
        with ZipFile(SAMPLES["video"][0]) as z:
            return z.read("videos/"+row["video"])
    return (ROOT/row["video"]).read_bytes()


def cache(row):
    import numpy as np
    path=OUT/(row["code"]+".npz")
    if path.is_file():
        return
    blob=read_clip(row)
    frames,times,info=decode_video(blob,sampling="adaptive")
    tmp=path.with_suffix(".tmp.npz")
    np.savez(tmp,images=np.stack([np.asarray(im) for im in frames]),times=times,
             indices=info["indices"],sha=hashlib.sha256(blob).hexdigest())
    tmp.replace(path)


def load(row):
    import numpy as np
    from PIL import Image
    with np.load(OUT/(row["code"]+".npz"),allow_pickle=False) as f:
        return [Image.fromarray(x) for x in f["images"]],f["times"].tolist(),f["indices"].tolist(),str(f["sha"])


def baseline():
    import torch
    from .zh_study import packed
    from .qwen_chat import QwenChat
    from .story import policy,prepare_views
    torch.set_num_threads(4)
    path=OUT/"baseline.jsonl"
    rows=jobs()
    seen=previous(path)
    assert all(all(v[key]==r[key] for key in r) for v,r in zip(seen,rows))
    if len(seen)==len(rows):
        return
    run=QwenChat()
    with torch.inference_mode(),path.open("a",encoding="utf8") as f:
        for i in range(len(seen),len(rows),6):
            batch=rows[i:i+6]
            args=[]
            info=[]
            for row in batch:
                frames,times,indices,sha=load(row)
                q=row["q"]+SHORT
                assert policy(q)=="motion"
                kind,views,times,notes=prepare_views(frames,times,q,"motion")
                encoded=run.encode(kind,views)
                args.append(run.prepare(encoded,kind,times,q,[],notes)[0])
                info.append(dict(**row,indices=indices,sha=sha,visual=len(encoded.values)))
            for meta,response in zip(info,packed(run,args),strict=True):
                print(json.dumps(dict(**meta,**response),ensure_ascii=False),file=f,flush=True)
            print("generated",i+len(batch),len(rows),flush=True)


if __name__=="__main__":
    import sys
    OUT.mkdir(parents=True,exist_ok=True)
    if "--cache" in sys.argv:
        with ThreadPoolExecutor(3) as workers:
            for i,_ in enumerate(workers.map(cache,jobs()),1):
                if i%10==0:
                    print("cached",i,flush=True)
    else:
        baseline()
