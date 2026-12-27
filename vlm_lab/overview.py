"""Build the local landing page for the offline replays from verified archives."""
import argparse
from html import escape
from pathlib import Path
import json


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def line(name, kept, total):
    pct = kept*100/total
    return (f'<div class="line"><div><span>{escape(name)}</span><strong>{kept:.1f} / {total}</strong></div>'
            f'<div class="rail"><i style="width:{pct:.4f}%"></i></div></div>')


def block(title, text, body):
    return f'<article><h2>{escape(title)}</h2><p>{escape(text)}</p>{body}</article>'


def rows(observations):
    return '<div class="table"><table><thead><tr><th>方案</th><th>单题答对</th><th>两题全对</th><th>复测时延</th></tr></thead><tbody>' + ''.join(
        f'<tr><td>{escape(name)}</td><td>{a}</td><td>{b}</td><td>{ms:.1f} ms</td></tr>' for name,a,b,ms in observations
    ) + '</tbody></table></div>'


def build(root,output,image_name,video_name,detail_name=None,fusion_name=None,temporal_name=None,replay_name=None,refine_name=None):
    image = load(root/"gqa/summary.json")
    video = load(root/"video-test/summary.json")
    repeat = load(root/"video-recheck/summary.json")
    dev = load(root/"image-transfer/summary.json")
    if (image["n"],video["n"],dev["questions"]) != (256,144,48):
        raise ValueError("Incomplete archive")
    gi = image["modes"]
    vt = video["methods"]
    img_table = rows([(label,gi[name]["correct"],gi[name]["both"],image["repeat"][name]["median_ms"])
                      for name,label in (("full","未压缩"), ("zip","VisionZip"), ("adaptive","自适应删除"), ("fusion","自适应融合"))])
    vid_table = rows([(label,vt[name]["correct"],vt[name]["both"],repeat["times"][name]["median_ms"])
                      for name,label in (("full","未压缩"), ("frame","逐帧等额"), ("joint","单向组合"), ("dual","双向组合"))])
    im = gi["fusion"]
    dx = image["contrasts"]["fusion-full"]
    dy = video["contrasts"]["dual-full"]
    def comparison(c):
        return (f'相对未压缩，改对 {c["gain"]} 题，改错 {c["loss"]} 题。准确率差 {c["pp"]:+.2f} 个百分点，'
                f'配对重采样 95% 区间 [{c["low"]:+.2f}, {c["high"]:+.2f}]。')
    def link(filename,title):
        if not (output.parent/filename).is_file():
            raise FileNotFoundError(filename)
        return f'<a href="{escape(filename,quote=True)}">{escape(title)}<span>↗</span></a>'
    first = block("同一张图，换一个问题", "GQA 验证子集 · 128 张图片 · 256 道英文短答",
                  line("自适应融合 · 第 4 层后",im["mean"],576)+img_table+
                  '<p>'+comparison(dx)+'</p>'+link(image_name, '打开图像实验'))
    second = block("同一道题，视频倒放", "TempCompass 留出子集 · 72 对视频 · 144 道多选",
                   line("双向组合 · 最终作答阶段",video["k"],512)+vid_table+
                   '<p>'+comparison(dy["answer"])+'</p>'+link(video_name, '打开视频实验'))
    dm = dev["modes"]
    detail=""
    if detail_name:
        data=load(root/"detail/hold/summary.json")
        left,right=(data["methods"][k] for k in ("content","guard"))
        detail=('<article class="details"><div><h2>小目标保护，能让模型答得更准吗？</h2>'
                f'<p>独立留出 {data["images"]} 张图 · 同预算下，{right["small"]["n"]} 道小目标题的平均框覆盖率从 '
                f'{left["small"]["coverage"]:.2f}% 升至 {right["small"]["coverage"]:.2f}%。'
                f'全部 {data["questions"]} 题答对数由 {left["all"]["correct"]} 增至 {right["all"]["correct"]}。'
                '可逐题查看漏选与错答。</p></div>'+link(detail_name,"打开小目标实验")+'</article>')
    if fusion_name:
        data=load(root/"fusion/hold/summary.json")
        stats=data["links"]
        before=100*stats["strict"]["sources"]/data["available"]
        after=100*stats["expanded"]["sources"]/data["available"]
        detail+=('<article class="details"><div><h2>被移出的图块，还能影响回答吗？</h2>'
                 f'<p>另取 {data["images"]} 张图、{data["questions"]} 道题。固定选区，移出格中参与融合的比例从 '
                 f'{before:.1f}% 增至 {after:.1f}%（排除纯填充格）。'
                 f'原融合、扩大融合和局部补偿分别答对 {data["methods"]["strict"]["correct"]}、'
                 f'{data["methods"]["pool"]["correct"]} 和 {data["methods"]["local"]["correct"]} 题。'
                 '点选来源格，查看权重、信息去向与七组预测。</p></div>'
                 +link(fusion_name,"打开融合实验")+'</article>')
    if temporal_name:
        s=load(root/"temporal/fresh/summary.json")
        before,after=(s["methods"][m] for m in ("dual","project"))
        detail=('<article class="details"><div><h2>跨帧融合，会抹平动作变化吗？</h2>'
                f'<p>{s["sources"]} 个新视频 · {s["questions"]} 道多选。作答时平均保留 '
                f'{s["kept"]/s["questions"]:.1f} / 512 格。原双向和投影分别答对 '
                f'{before["correct"]}、{after["correct"]} 题。'
                '逐帧跟踪一次融合，比较六种方法和本机实测耗时。</p></div>'
                +link(temporal_name,"打开跨帧实验")+'</article>')+detail
    if replay_name:
        speed=load(root/"replay/fresh/summary.json")["speed"]
        detail=('<article class="details"><div><h2>同一道题，哪些步骤能提速？</h2>'
                f'<p>12 个视频各测五轮，共 300 次。关闭特征复用后，投影方案的中位耗时从 '
                f'{speed["orig_project"]["ms"]:.1f} ms 变为 {speed["fast_project"]["ms"]:.1f} ms。'
                f'同样优化后的全量模型为 {speed["fast_full"]["ms"]:.1f} ms。'
                '逐个查看五种配置和原始测量值。</p></div>'
                +link(replay_name,"打开加速实验")+'</article>')+detail
    if refine_name:
        refined=load(root/"refine/summary.json")
        speed=refined["video"]["timing"]["local"]["full"]["ratio"]
        detail=('<article class="details latest"><div><h2>延后压缩和单次探测</h2>'
                f'<p>固定保留位置，图像答对数从 185 增至 197，追加组从 43 增至 46。'
                f'视频改用单次探测和邻接表后，相对同样优化的全量模型，配对耗时降低 {(1-speed)*100:.2f}%。'
                '可按题号核查答案，或逐轮查看 384 次计时。</p></div>'
                +link(refine_name,"打开最新复测")+'</article>')+detail
    seen = load(root/"image-transfer/geometry.json")
    coverage=load(root/"gqa/diagnostics.json")["coverage"]
    facts = [
        ("换问题会改变保留区域吗？",
         f'在固定预算下，同图两问选区平均交并比为 {100*image["mean_iou"]:.1f}%。当前问题的选区平均覆盖题干对象框的 {coverage["fixed"]:.1f}%，换用另一问的选区后为 {coverage["swap"]:.1f}%。图像页选择“交换选区”，再勾选“标出题干对象”即可查看。'),
        ("模型能认出时间方向吗？",
         '视频页点击第 54 对风机旋转，双向组合两边都答对，但原版的 B 与 C 得分并列，按顺序取 B。再看第 9 对太阳升降，两边都答反。应分别核对答对数、两边均答对和得分并列。'),
        ("成对保留能迁移到图像模型吗？",
         f'另用 24 张开发图验证。原方法和成对保留组合分别答对 {dm["fusion"]["correct"]}、{dm["joint"]["correct"]} 题，共 48 题。换问后选区平均交并比由 {seen["adaptive"]["iou"]:.1f}% 降到 {seen["joint"]["iou"]:.1f}%，对象覆盖率由 {seen["adaptive"]["coverage"]:.1f}% 升到 {seen["joint"]["coverage"]:.1f}%。选区更随问题改变，答对数持平。'),
        ("为什么标记减少，推理还可能变慢？",
         '视频方法要先按正反两种顺序比较问题和通用提示，再决定如何压缩。完整视觉编码和四次浅层探测都有开销。两组时延均取相同任务内复测的中位数，含预处理到首次作答。两种模型、题型和计时终点各有差异，请在同一张表里比较。')
    ]
    notes = ''.join(f'<div class="note"><h3>{escape(h)}</h3><p>{escape(t)}</p></div>' for h,t in facts)
    html = Path(__file__).with_name("overview.html").read_text(encoding="utf8")
    html = html.replace("<!--OBSERVATIONS-->",detail+first+second).replace("<!--NOTES-->",notes)
    output.write_text(html,encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("examples"))
    parser.add_argument("--output", type=Path, default=Path("runs/index.html"))
    parser.add_argument("--image", default="demo.html")
    parser.add_argument("--video", default="video-report.html")
    parser.add_argument("--detail")
    parser.add_argument("--fusion")
    parser.add_argument("--temporal")
    parser.add_argument("--replay")
    parser.add_argument("--refine")
    args=parser.parse_args()
    build(args.root,args.output,args.image,args.video,args.detail,args.fusion,args.temporal,args.replay,args.refine)
