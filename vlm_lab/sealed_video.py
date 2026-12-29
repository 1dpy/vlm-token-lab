"""Transfer the frozen video method to MVBench Action Antonym. No answer is passed to inference."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import json
import numpy as np
from .sealed import digest,read,OUT
from .get_moments import URL

ROOT=Path("data/transfer")
META="action_antonym.json"
ARCH="ssv2_video.zip"
HASH={META:"0ebbec1f540f598a82bf27f569e7377fdc5c4b6e62d53d3847a88abb785f5513",
      ARCH:"8493fe3762bdc205b587c4d02e016f9ccbb314b523ed0bf2c5bdbe367456d1e9"}
BUDGETS=(128,176,256)
MODES=("full","uniform","drop","merge","k128","k176","k256")


def download():
    from .get_video import get
    for folder,f in (("json",META),("video",ARCH)):
        get((URL+folder+"/"+f,ROOT/f,HASH[f]))


def frames(blob):
    import av
    with av.open(BytesIO(blob)) as container:
        images=[(float(f.time),f.to_image()) for f in container.decode(video=0)]
    t=np.asarray([s for s,_ in images])
    t-=t[0]
    assert len(t)>=2 and np.all(np.diff(t)>0)
    pick=abs(np.linspace(0,t[-1],8)[:,None]-t).argmin(1)
    if len(set(pick))<8:
        pick=np.linspace(0,len(t)-1,8).round().astype(int)
    return [images[i][1] for i in pick],t[pick].tolist()


def prompt(question,options,shift):
    assert len(set(options))==3
    return question+"\n"+"\n".join(f"{letter}. {options[(i+shift)%3]}" for i,letter in enumerate("ABC"))


def evaluate(runner,images,times,question,options):
    from .evidence import make_plan,apply_plan
    from .temporal import mix
    from .order_probe import END
    import torch
    visual=runner.encode(images)[0]
    rows=[]
    for shift in range(3):
        text=prompt(question,options,shift)
        ids,span=runner.prompt(text+END,times)
        attn=runner.score(ids,span,visual)
        plans={k:make_plan(visual,attn,np.ones(512),(8,8,8),budget=k) for k in BUDGETS}
        equal=np.linspace(0,511,176).round().astype(int).tolist()
        mid=plans[176]
        results={}
        for method in MODES:
            if method=="full":
                keep,x=list(range(512)),visual
            elif method=="uniform":
                keep,x=equal,visual[equal]
            elif method=="drop":
                keep,x=mid.kept,visual[mid.kept]
            elif method=="merge":
                keep,x=mid.kept,apply_plan(visual,mid)
            else:
                plan=plans[int(method[1:])]
                keep,x=plan.kept,mix(visual,plan,"project")[0]
            pred,logits=runner.predict(runner.inputs(ids,x,keep),"ABC")
            results[method]=dict(pred="ABC".index(pred),scores=logits,k=len(keep))
        rows.append(dict(shift=shift,values=results))
    return rows


def run():
    import torch,transformers
    from .media import VideoRunner
    from .replay_runner import ReplayRunner
    torch.set_num_threads(4)
    download()
    assert all(digest((ROOT/f).read_bytes())==h for f,h in HASH.items())
    meta=read(ROOT/META)
    assert len({r["video"] for r in meta})==len(meta)==200
    folder=OUT/"video"
    folder.mkdir(parents=True,exist_ok=True)
    config=dict(hashes=HASH,torch=torch.__version__,transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(),code={f:digest(Path(__file__).with_name(f+".py").read_bytes().replace(b"\r\n",b"\n"))
                for f in ("sealed_video","media","evidence","replay_runner","replay_kernels","temporal")})
    marker=folder/"design.json"
    if marker.exists():
        assert read(marker)==config
    marker.write_text(json.dumps(config,indent=2)+"\n",encoding="utf8")
    runner=None
    try:
        with ZipFile(ROOT/ARCH) as z,torch.inference_mode():
            for i,r in enumerate(meta):
                path=folder/f"{i:03}.json"
                blob=z.read("ssv2_video/"+r["video"])
                sha=digest(blob)
                if path.exists():
                    assert read(path)["sha"]==sha
                    continue
                if runner is None:
                    runner=ReplayRunner(VideoRunner())
                a=evaluate(runner,*frames(blob),r["question"],r["candidates"])
                row=dict(source=i,sha=sha,answer=r["candidates"].index(r["answer"]),rows=a)
                tmp=path.with_suffix(".tmp")
                tmp.write_text(json.dumps(row),encoding="utf8")
                tmp.replace(path)
                if (i+1)%5==0:
                    print("checked",i+1,len(meta),flush=True)
    finally:
        if runner is not None:
            runner.close()


if __name__=="__main__":
    run()
