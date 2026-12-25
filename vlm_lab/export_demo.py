"""Export a portable set of three offline HTML files. Media stays local."""
import argparse
from pathlib import Path

from .demo import page, payload
from .overview import build as overview
from .video_report import build as video
from .results import load, summarize


def export(output, root, cache):
    output.mkdir(parents=True,exist_ok=True)
    image_name="05 图像同图换问与压缩对照实验.html"
    video_name="07 视频倒放与压缩对照实验.html"
    folder=root/"gqa"
    study = summarize(load(folder/"design.json"),load(folder/"records.json"),load(folder/"timing.json"))
    if study != load(folder/"summary.json"):
        raise ValueError("The image archive failed its summary check")
    (output/image_name).write_bytes(page(payload(folder)))
    video(root/"video-test", output/video_name, cache, root/"video-recheck")
    overview(root,output/"00 实验总览.html", image_name, video_name)
    print("Open",output/"00 实验总览.html")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("runs/showcase"))
    p.add_argument("--root",type=Path,default=Path("examples"))
    p.add_argument("--cache",type=Path,default=Path("runs/filmstrip-v1"))
    args=p.parse_args()
    export(args.output,args.root,args.cache)
