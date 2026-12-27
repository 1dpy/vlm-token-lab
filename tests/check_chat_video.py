"""Paired spot check of free-chat frame selection on the fixed audit sample."""
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile
import pyarrow.parquet as pq

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vlm_lab.qwen_chat import QwenChat
from vlm_lab.studio_io import SAMPLES, decode_video


def main():
    clips=json.loads(Path("runs/chat-audit.json").read_bytes())["clips"]
    quiz=pq.read_table("data/tempcompass/test-00000-of-00001.parquet").to_pylist()
    run=QwenChat()
    rows=[]
    path=Path("runs/chat-answers.json")
    resume=json.loads(path.read_bytes()) if "--add-matched" in sys.argv else []
    if resume:
        assert len(resume)==len(clips)
    with ZipFile(SAMPLES["video"][0]) as z:
        for case in clips:
            source=Path(case["video"]).stem
            index,item=next((i,x) for i,x in enumerate(quiz) if x["video_id"]==source)
            prompt=item["question"]+"\n请根据视频只回答正确选项的英文字母。"
            record=dict(video=source,row=index,dim=item["dim"],correct=item["answer"][0])
            if resume:
                old=resume[len(rows)]
                assert all(record[k]==old[k] for k in record) and old["adaptive"]["frames"]==case["selected"]
                record=old.copy()
            data=z.read(case["video"])
            for mode in (["matched"] if resume else ["fixed8","adaptive","matched"]):
                if mode!="adaptive":
                    frames,times=decode_video(data,uniform_count=8 if mode=="fixed8" else case["selected"])
                    for frame in frames:
                        frame.thumbnail((1024,1024))
                else:
                    frames,times,meta=decode_video(data,adaptive=True)
                    assert meta["indices"]==case["indices"]
                result=run.chat("video",frames,times,prompt,[],4,False,{},lambda _:None)
                label=result["full"]["text"]
                match=re.match(r"^([A-D])(?:\b|[.、])",label)
                predicted=match[1] if match else None
                record[mode]=dict(frames=len(times),visual_tokens=result["count"],predicted=predicted,
                                  hit=record["correct"]==predicted)
            assert record["adaptive"]["visual_tokens"]==record["matched"]["visual_tokens"]
            rows.append(record)
            print(len(rows),source,record["correct"],record["fixed8"]["predicted"],
                  record["adaptive"]["predicted"],record["matched"]["predicted"],flush=True)
    path.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf8")
    print({k:sum(r[k]["hit"] for r in rows) for k in ("fixed8","adaptive","matched")})


if __name__=="__main__":
    main()
