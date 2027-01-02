"""Build an offline Chinese reader for the public rank records. No media or index."""
import argparse
from html import escape
import json
from pathlib import Path

from .library_region_check import evaluate
from .library_region_eval import MANIFEST, manifest
from .revision import REVISION


def table(head, rows):
    markup = "".join("<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in r)+"</tr>" for r in rows)
    return "<div class=scroll><table><thead><tr>"+"".join(
        f"<th>{s}</th>" for s in head)+"</tr></thead><tbody>"+markup+"</tbody></table></div>"


def render(revision=REVISION):
    report = evaluate(public=True)
    records = [json.loads(s) for s in (MANIFEST.parent/"region-results.jsonl").read_bytes().splitlines()]
    _, cases = manifest()
    r, v, pair = report["clear"], report["vague"], report["pair"]
    idx, latency = report["index"], report["latency"]
    labels = ["全图原序 · 均衡", "全图原序 · 宽松", "全图颜色重排", "仅重排均衡池", "局部重排 · 宽松池"]
    count = sum(a["n"] for a, c in zip(records, cases) if c["group"]=="clear")
    wide = sum(a["m"] for a, c in zip(records, cases) if c["group"]=="clear")
    def pct(x):
        return f"{x}  ({100*x/r['count']:.1f}%)"
    score = table(["方法","首位","前三","找回指定照片","平均展示"], [
        [name, *(pct(r[k][j]) for k in ("top1","top3","recall")), f"{(wide if j==1 else count)/r['count']:.2f}"]
        for j,name in enumerate(labels)])
    topics = dict(top="上装",bottom="下装",vehicle="交通工具",gear="随身物品")
    detail = table(["类别","样本","全图首位","局部首位","改对","改错","检出同类框 / 解析成功"], [
        [topics[k], x["count"], x["top1"][0], x["top1"][-1], x["gain"], x["loss"],
         f'{x["detected"]} / {x["parsed"]}'] for k,x in report["by_topic"].items()])
    timing = table(["查询路径","中位数（ms）","P90（ms）","显存峰值（MiB）"], [
        [n, *latency[k], latency[k+"_peak"]] for k,n in
        [("base","正式均衡"),("global","扩大全图候选"),("local","局部重排")]])
    group = dict(clear="明确", vague="模糊", near="近似无目标", far="跨场景无目标")
    filters = dict(all="全部", win="改到首位", lose="丢掉首位", back="补回", drop="掉出", **group)
    options = "".join(f'<option value="{k}">{name}</option>' for k,name in filters.items())
    body = []
    for case, row in zip(cases,records):
        ranks = row["ranks"]
        before, after = ranks[0], ranks[-1]
        tags = ["all",case["group"]]
        if after == 1 and before != 1:
            tags.append("win")
        if before == 1 and after != 1:
            tags.append("lose")
        if not before and after:
            tags.append("back")
        if before and not after:
            tags.append("drop")
        badge = " · ".join(filters[k] for k in tags[2:]) or "—"
        caption = escape(case["q"])
        subject = topics.get(case.get("topic"),group[case["group"]])
        if case["target"]:
            values = "".join(f"<td>{n or '—'}</td>" for n in ranks)
        else:
            values = f'<td colspan=5>均衡 {row["n"]} 张　宽松 {row["m"]} 张　局部 {row["shown"]} 张</td>'
        body.append(f"""<tr data-tags="{' '.join(tags)}"><td>{row['i']+1:03d}</td>
<td class=q>{caption}<small>{subject}　{escape(case['target'])}</small></td>{values}<td>{badge}</td></tr>""")
    gate = "通过预设门槛，可进一步做产品验证" if report["eligible"] else "未通过预设门槛，保留正式版排序"
    near, far = report["near"], report["far"]
    a, b = r["top1"][0], r["top1"][-1]
    return f"""<!DOCTYPE html><html lang=zh-CN><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>拾景 · 局部颜色检索实测</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f6f5f0;color:#152c2e;font:16px/1.8 'Microsoft YaHei',sans-serif}}
main{{max-width:1060px;margin:auto;padding:44px 28px 90px}}header{{border-bottom:2px solid #1f514d;padding-bottom:20px}}
header span,small,footer{{color:#486463;font-size:13px}}h1,h2{{line-height:1.4;letter-spacing:-.02em}}
h1{{font-size:clamp(27px,4vw,39px);margin:15px 0}}h2{{font-size:22px;margin:36px 0 12px}}
p{{max-width:870px}}.stats{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:22px 0}}
.stats div{{background:#164e4c;color:white;padding:16px 20px;border-radius:14px}}strong{{display:block;font-size:27px;color:#dcf2cd}}
.scroll{{border:1px solid #d2ded9;border-radius:12px;overflow:auto;background:#fff}}
table{{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:11px 15px;border-bottom:1px solid #e6ece9}}tr:last-child td{{border:0}}
th{{background:#e4eee8;color:#345b57}}th:first-child,td:first-child,.q{{text-align:left}}
.q{{min-width:215px;max-width:340px;white-space:normal}}small{{display:block}}[data-tags~=win]{{background:#eff9ed}}
[data-tags~=lose]{{background:#fff1e9}}select,input{{font:inherit;border:1px solid #9eb8b2;border-radius:8px;padding:6px 10px;max-width:100%}}
form{{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:14px 0}}footer{{margin-top:26px;overflow-wrap:anywhere}}
@media(max-width:650px){{main{{padding:25px 14px}}.stats{{grid-template-columns:1fr;gap:6px}}.stats div{{display:flex;align-items:center;justify-content:space-between;padding:10px 14px}}strong{{font-size:21px}}}}
</style><main><header><span>拾景　/　相册检索研究　　应用实验 · {escape(revision[:7])}</span>
<h1>看清衣服的颜色，能把照片排得更准吗？</h1><b>{gate}</b></header>
<div class=stats><div>首位命中 · 96 条<strong>{a} → {b}</strong></div><div>前三命中<strong>{r['top3'][0]} → {r['top3'][-1]}</strong></div>
<div>展示列表里找到目标<strong>{r['recall'][0]} → {r['recall'][-1]}</strong></div></div>
<p>在同一本相册中找事先指定的照片。局部方案把 {r['gain']} 张目标推到首位，也让 {r['loss']} 张原先排第一的照片掉了下去。
首位命中率差 {100*(b-a)/r['count']:+.3f} 个百分点，按目标配对重抽 10,000 次的 95% 区间为 {r['ci95_pp'][0]} 至 {r['ci95_pp'][1]} 个百分点。</p>
<h2>把多展示和排得更准分开看</h2><p>宽松档最多展示 16 张。其他各行均展示原均衡档的张数，最多 8 张。
在扩大后的同一候选池里，按全图原序截断就回到均衡结果。局部重排从均衡列表外补回 {r['recovered']} 张，同时挤掉 {r['lost']} 张目标。</p>
{score}<h2>哪些物体容易出错</h2>{detail}
<p>识别出不确定语气、多重绑定或无法解析时，回退到原序。检测框内同时评估颜色像素和图文相似度。没有同类框的照片保留原分。分数只用于比较顺序。</p>
<p>另把目标和颜色出现在其他物体上的干扰图单独比较，{pair['count']} 组中，全图原序、全图颜色重排和局部重排分别有
{pair['wins'][0]}、{pair['wins'][1]}、{pair['wins'][2]} 组把目标排在前面。配对复用了 {len({c['foil'] for c in cases if 'foil' in c})} 张干扰图。</p>
<h2>记不清或相册中没有时</h2>
<p>32 条模糊描述有 {v['changed']} 条改变顺序，首位命中 {v['top1'][0]} → {v['top1'][-1]}。
快速搜索在 {near['returned']}/12 条相近无目标题和 {far['returned']}/12 条跨场景无目标题仍返回了照片。局部方法沿用原展示数量，所以不会改善空结果判断。这轮未启用千问复核。</p>
<h2>本机等待时间</h2>{timing}
<p>RTX 4060 Laptop，预热后逐条清除查询缓存，含中文编码，轮换运行顺序。P90 表示约九成查询用时在此以内。显存为 PyTorch 已分配峰值。
192 张图片的全图建库用时 {idx['base_ms']/1000:.2f} 秒。额外逐图处理累计 {idx['local_ms']/1000:.2f} 秒，含全图颜色消融，峰值 {idx['region_peak']:.0f} MiB。
首次装载检测器与准备提示词另耗 {(idx['detector_ms']+idx['prompts_ms'])/1000:.2f} 秒。</p>
<h2>逐条核对</h2><p>数字为目标名次，横线表示没进入列表。选择“丢掉首位”或“掉出”可查看失败样本。</p>
<form onsubmit="return false"><select id=pick aria-label="筛选结果">{options}</select><input id=text aria-label="搜索题目" placeholder="搜索描述或图片编号"><output id=total></output></form>
<div class=scroll><table><thead><tr><th>编号</th><th class=q>中文描述 / GQA 编号</th><th>均衡</th><th>宽松</th><th>全图颜色</th><th>池内局部</th><th>扩大局部</th><th>变化</th></tr></thead>
<tbody>{''.join(body)}</tbody></table></div>
<footer>真实 GQA 公开照片，AI 辅助看图编写并核对检索描述。仅代表本次固定图库与模拟输入。独立于正式 R34 论文和答辩。<br>协议 26a0a22　题单与实现 d4ebe74　报告源码 {escape(revision)}</footer></main>
<script>
const pick=document.querySelector('#pick'), needle=document.querySelector('#text');
function filterRows(){{
 let n=0;
 for(const r of document.querySelectorAll('[data-tags]')){{
 r.hidden=!r.dataset.tags.split(' ').includes(pick.value)||!r.textContent.includes(needle.value.trim());
 if(!r.hidden)n++;
 }}
 document.querySelector('#total').value=n+' 条';
}}
pick.onchange=needle.oninput=filterRows;filterRows();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New .html file")
    dest = parser.parse_args().destination
    if dest.suffix.lower() != ".html" or dest.exists():
        parser.error("Specify a new HTML path")
    dest.write_text(render(), encoding="utf8")
