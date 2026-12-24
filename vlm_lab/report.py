"""Create a self-contained, offline diagnostic page from a saved two-question run."""
import argparse
import html
import json
from pathlib import Path


def grid(kept):
    # Geometry mirrors fixture() in probe.py. Each cell maps to one 64x64 input patch.
    mask = []
    for i in range(64):
        color = "none" if i in kept else "#07192ce0"
        mask.append(f'<rect x="{i%8*64}" y="{i//8*64}" width="64" height="64" '
                    f'fill="{color}" stroke="#9aafc9" stroke-width="1.5"/>')
    return ('<svg viewBox="0 0 512 512" role="img" aria-label="视觉标记保留区域">'
            '<rect width="512" height="512" fill="white"/>'
            '<rect x="32" y="160" width="192" height="192" fill="red"/>'
            '<circle cx="384" cy="256" r="96" fill="blue"/>'
            + "".join(mask) + "</svg>")


def page(r):
    panels = []
    q = r["cases"]
    for key, title in [("original", "原始输入"), ("pruned", "仅筛选"),
                       ("merged", "筛选与融合"), ("swapped", "交换选区")]:
        cards = []
        for i, case in enumerate(q):
            chosen = q[1-i if key == "swapped" else i]["kept_indices"]
            if key == "original":
                chosen = range(64)
            answer = html.escape(case["answers"][key]) or "（空回答）"
            label = ["方形是什么颜色？", "圆形是什么颜色？"][i]
            expected = html.escape(case["expected"])
            count = f"保留 {len(chosen)} / 64"
            if key == "merged":
                count += f'　另有 {case["merged_count"]} 个标记参与融合'
            cards.append(f"""<article><h2>{label}</h2><p lang="en">{html.escape(case["question"])}</p>
              {grid(chosen)}<small>{count}</small>
              <footer>模型回答 <b>{answer}</b>　参考答案 <strong>{expected}</strong></footer></article>""")
        panels.append(f'<section class="{key}" aria-label="{title}">' + "".join(cards) + '</section>')
    bars = "".join(
        f'<div title="第 {i+1} 层重合 {n} 个"><span>{n}</span>'
        f'<i style="height:{n / r["keep_count"] * 76:.2f}px"></i><small>{i+1}</small></div>'
        for i, n in enumerate(r["shared_count_by_layer"])
    )
    return TEMPLATE.replace("@bars", bars).replace("@panels", "".join(panels)).replace(
        "@device", html.escape(r["device"])).replace("@n", str(r["keep_count"])).replace(
        "@common", str(r["shared_count"])).replace("@layer", str(r["layer_zero_based"] + 1))


TEMPLATE = """<!doctype html>
<html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一幅图，不同问题 ｜ 视觉标记实验 01</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f8;color:#132b39;font:16px/1.62 system-ui,'Microsoft YaHei',sans-serif}
main{margin:auto;max-width:960px;padding:38px 22px}header{letter-spacing:2px;color:#11685d;font-size:13px;font-weight:700}
h1{font-size:clamp(25px,4vw,38px);letter-spacing:-1px;margin:8px 0}p{margin:0;color:#4a6473}
label{display:inline-block;margin:22px 4px 14px 0;border:1px solid #c5d2da;padding:8px 16px;border-radius:24px;cursor:pointer;font-size:15px}
input{position:absolute;opacity:0}input:focus-visible+label{outline:3px solid #d69027}
input:checked+label{background:#105e55;color:white;border-color:#105e55}
section{display:none;grid-template-columns:1fr 1fr;gap:16px}
#a:checked~.original,#b:checked~.pruned,#c:checked~.merged,#d:checked~.swapped{display:grid}
article{background:white;border:1px solid #dae2e8;padding:22px;border-radius:14px}
article p,small{font-size:13px;display:block;color:#506877}h2{margin:0 0 2px;font-size:21px}
svg{display:block;width:min(100%,300px);margin:18px auto 10px}small{text-align:center}
footer{border-top:1px solid #e1e9ed;padding-top:14px;margin-top:15px;font-size:14px}
b,strong{font-size:17px}b{color:#09675b}aside{margin-top:22px;font-size:15px}aside p{margin:6px 0}
@media(max-width:660px){section{grid-template-columns:1fr}label{padding:6px 10px;margin:8px 2px 6px 0;font-size:13px}main{padding:18px 12px}}
.chart{display:flex;min-width:640px;align-items:end;gap:3px;text-align:center;font:12px system-ui;color:#335460}
.chart div{flex:1}.chart i{display:block;margin:4px 0;background:#83bfb6;border-radius:3px 3px 0 0}
.chart div:nth-child(@layer) i{background:#105e55}.chart small{font-size:11px}
.scroll{overflow-x:auto;padding:12px 0}h3{font-size:17px;margin:20px 0 0}
</style>
<main><header>VLM TOKEN LAB　 /　实验 01</header>
<h1>同一幅图，换个问题会留下哪些区域？</h1>
<p>切换下方模式，比较两道题的保留区域和实际回答。暗色表示筛选时未保留的位置。</p>
<input id="a" type="radio" name="view"><label for="a">原始输入</label>
<input id="b" type="radio" name="view" checked><label for="b">仅筛选</label>
<input id="c" type="radio" name="view"><label for="c">筛选与融合</label>
<input id="d" type="radio" name="view"><label for="d">交换选区</label>
@panels
<aside><b>怎样读这次结果</b>
<p>两题各保留 @n 个位置，其中 @common 个重合。交换选区时，文字问题不变，改用另一题选中的位置，不做融合。融合模式下，部分暗色位置的特征仍会传给相邻标记。</p>
<p>网格表示视觉标记在原图上的对应位置。视觉编码器已经整合了上下文，因此暗色区域的信息仍可能存在于亮色区域的特征里。</p>
<h3>逐层检查　·　两道题共有多少个保留位置？</h3>
<div class="scroll"><div class="chart">@bars</div></div>
<p>下方数字为层号，上方数字为重合数。深绿色是本次生成选用的层。重合少只表示选择发生变化，不能说明回答更准。</p>
<p>本页读取一次运行的结果，切换模式不会重新推理。两道合成题只用于检查流程，不能估算真实准确率或加速效果。</p>
<small>SmolVLM-256M-Instruct　·　第 @layer 层　·　@device</small></aside></main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/report.html"))
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(page(json.loads(args.input.read_text(encoding="utf-8"))), encoding="utf-8")
