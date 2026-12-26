"""Export local HTML replays and their landing page. Media stays local."""
import argparse
from pathlib import Path

from .demo import page, payload
from .overview import build as overview
from .video_report import build as video
from .results import load, summarize


def export(output, root, cache,with_detail=False,with_fusion=False,with_temporal=False,with_replay=False):
    output.mkdir(parents=True,exist_ok=True)
    image_name="05 图像同图换问与压缩对照实验.html"
    video_name="07 视频倒放与压缩对照实验.html"
    folder=root/"gqa"
    study = summarize(load(folder/"design.json"),load(folder/"records.json"),load(folder/"timing.json"))
    if study != load(folder/"summary.json"):
        raise ValueError("The image archive failed its summary check")
    (output/image_name).write_bytes(page(payload(folder)))
    video(root/"video-test", output/video_name, cache, root/"video-recheck")
    detail_name=None
    if with_detail:
        from .detail_report import build as detail
        detail_name="10 小目标保护与对照实验.html"
        detail(output/detail_name)
    fusion_name=None
    if with_fusion:
        from .fusion_report import build as fusion
        fusion_name="11 冗余信息融合与注意力补偿实验.html"
        fusion(output/fusion_name)
    temporal_name=None
    if with_temporal:
        from .temporal_report import build as temporal
        temporal_name="12 视频跨帧融合与时间变化实验.html"
        temporal(output/temporal_name,cache)
    replay_name=None
    if with_replay:
        from .replay_report import build as report
        replay_name="13 视频推理加速与一致性实验.html"
        report(output/replay_name,root/"replay")
    overview(root,output/"00 实验总览.html",image_name,video_name,detail_name,fusion_name,temporal_name,replay_name)
    print("Open",output/"00 实验总览.html")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("runs/showcase"))
    p.add_argument("--root",type=Path,default=Path("examples"))
    p.add_argument("--cache",type=Path,default=Path("runs/filmstrip-v1"))
    p.add_argument("--with-detail",action="store_true",help="Include experiment 10 after preparing its additional GQA images")
    p.add_argument("--with-fusion",action="store_true",help="Include experiment 11 with local GQA images")
    p.add_argument("--with-temporal",action="store_true",help="Include the cross-frame projection study")
    p.add_argument("--with-replay",action="store_true",help="Include paired latency explorer")
    args=p.parse_args()
    export(args.output,args.root,args.cache,args.with_detail,args.with_fusion,args.with_temporal,args.with_replay)
