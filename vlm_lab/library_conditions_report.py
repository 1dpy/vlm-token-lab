"""Interactive evidence sheet, generated offline from the locked questions and logits."""
import argparse
from html import escape
import json
from pathlib import Path

from .library_conditions import plan
from .library_conditions_check import evaluate, replay
from .library_conditions_eval import MANIFEST, manifest
from .revision import REVISION


LABEL = {"fast":"快速均衡", "strict":"快速严格", "verify":"千问整句", "threshold":"整句收紧",
         "fold_only":"分项只折叠", "conditions":"分项核验"}
NAMES = dict(object="物体",color="颜色",action="动作",scene="场景",clause="补充条件",
             positive="明确目标",hard="缺一项",absent="无目标",soft_true="模糊且记对",soft_wrong="模糊且记错")


def table(header, rows):
    def line(values, tag):
        return "<tr>"+"".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)+"</tr>"
    return ("<div class=scroll><table><thead>"+line(header,"th")+"</thead><tbody>"+
            "".join(line(x,"td") for x in rows)+"</tbody></table></div>")


def card(c, row):
    results = replay(c,row)
    hints, terms = plan(c["q"])
    group = c["group"]
    tags = ["all",group]
    before, after = results["verify"],results["conditions"]
    target = bool(c["target"])
    if row["checks"]:
        tags.append("triggered")
    if not target and after[1]:
        tags.append("fp")
    if target and not after[0]:
        tags.append("miss")
    if before != after:
        tags.append("changed")
    if before[1] and not after[1]:
        tags.append("rescued" if not target else "hidden")
    if group in ("hard","positive"):
        label = f'第 {c["pair"]+1} 对 · {NAMES[c["axis"]]}'
    else:
        label = "单独对照"
    def status(m):
        rank, visible = results[m]
        if not visible:
            return "收起" if row["n"] and m not in ("fast","strict") else "空"
        if not target:
            return "误报"
        return f"第 {rank} 名" if rank else "漏找"
    statusline = "".join(f"<span>{LABEL[m]}　<b>{status(m)}</b></span>" for m in ("fast","verify","threshold","conditions"))
    explanation = "尚无候选" if not row["n"] else "整句未通过" if row["weak"] else "未拆出多个明确条件"
    evidence = ""
    if row["checks"]:
        proof = iter(row["checks"])
        header = ["初始位置","整句"]+[NAMES[k]+" · "+clause for k,clause in terms]
        lines = []
        for j, score in enumerate(row["scores"],1):
            lead = "★ " if row["initial"]==j else ""
            values = [f"{x:+.2f}" for x in next(proof)] if score>=0 else ["—"]*len(terms)
            lines.append([lead+str(j),f"{score:+.2f}",*values])
        evidence = table(header,lines)
    else:
        evidence = "<p>"+explanation+"，无额外分项推理。整句分差　"+("、".join(f"{s:+.2f}" for s in row["scores"]) or "—")+"</p>"
    return f"""<article data-tags="{' '.join(tags)}"><div class=eyebrow>{row['i']+1:03}　{label}　{NAMES[group]}</div>
<h3>{escape(c['q'])}</h3><div class=status>{statusline}</div><details><summary>查看判断依据</summary>
<p>目标编号　{escape(c['target'] or '预期无匹配')}<br>明确描述　{escape(hints.main)}<br>模糊线索　{escape(hints.optional or '无')}</p>
{evidence}<p>分项额外处理 {row['batches']} 批，耗时 {row['extra_ms']:.1f} ms。</p></details></article>"""


def render():
    report = evaluate()
    _, cases = manifest()
    rows = [json.loads(s) for s in (MANIFEST.parent/"conditions-results.jsonl").read_bytes().splitlines()]
    m = report["methods"]
    result = table(["方案","首位","前三","召回","近似误报 ↓","其他误报 ↓","整对成功","模糊召回"], [
        [LABEL[name],v["positive"]["first"],v["positive"]["three"],v["positive"]["recall"],
         v["hard_fp"],v["absent_fp"],v["both"],v["soft"]["recall"]] for name,v in m.items()])
    old, new = m["verify"],m["conditions"]
    split = table(["缺少的条件","快速均衡","千问整句","整句收紧","分项核验"], [
        [NAMES[k],*[m[name]["axis_fp"][k] for name in ("fast","verify","threshold","conditions")]]
        for k in old["axis_fp"]])
    cost, times = report["cost"], report["latency_ms"]
    timing = table(["路径","中位数（ms）","P90（ms）"], [
        [LABEL.get(name,"增量开销"),*[round(x,2) for x in times[name]]]
        for name in ("fast","strict","verify","conditions","extra")])
    summary = "满足离线指标门槛，仍需核对实际入口" if report["eligible"] else "未达到上线门槛，保留原有检查匹配"
    ci = report["ci95_pp"]["hard_fp_drop"]
    options = dict(all="全部",changed="展示结果有变化",triggered="触发分项",rescued="新增拦截",hidden="新增收起正例",
                   fp="仍有误报",miss="目标漏找",positive="明确正例",hard="相似负例",soft_true="模糊且记对",
                   soft_wrong="模糊且记错",absent="其他无目标")
    controls = "".join(f'<option value="{k}">{v}</option>' for k,v in options.items())
    cards = "".join(card(c,r) for c,r in zip(cases,rows))
    return f"""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>拾景 · 缺失条件核验</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f6f7;color:#1d3037;font:16px/1.75 'Microsoft YaHei',sans-serif}}
main{{max-width:1090px;margin:auto;padding:36px 26px 95px}}header{{border-bottom:2px solid #135757;padding-bottom:18px}}
.eyebrow,footer{{font-size:13px;color:#4b6768;letter-spacing:.03em}}h1,h2,h3{{line-height:1.4}}
h1{{font-size:clamp(25px,4vw,39px);margin:15px 0}}h2{{font-size:22px;margin:32px 0 10px}}
h3{{font-size:18px;font-weight:600;margin:8px 0 12px}}p{{max-width:900px}}
.stats{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0}}
.stats div{{background:#104f53;color:white;padding:18px 21px;border-radius:12px}}
strong{{display:block;font-size:30px;color:#d5f6dd}}.scroll{{overflow:auto;border-radius:12px;border:1px solid #d5e2e2;background:white}}
table{{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:10px 15px;border-bottom:1px solid #e5edec}}
th:first-child,td:first-child{{text-align:left}}th{{background:#e2efed;color:#355753}}tr:last-child td{{border:0}}
article{{background:white;border:1px solid #dce6e5;margin:10px 0;padding:18px;border-radius:12px}}
[data-tags~=rescued]{{border-left:5px solid #128367}}[data-tags~=hidden]{{border-left:5px solid #ba5831}}
.status,form{{display:flex;flex-wrap:wrap;gap:8px;align-items:center}}.status span{{background:#f1f5f5;padding:4px 9px;font-size:14px;border-radius:6px}}
details{{margin-top:12px;color:#446369;font-size:14px}}summary{{cursor:pointer;color:#136256;font-weight:bold}}
form{{position:sticky;top:0;padding:13px 0;background:#f4f6f7;z-index:2}}
select,input{{font:inherit;border:1px solid #a5bbba;border-radius:7px;max-width:100%;padding:6px 10px}}footer{{margin-top:30px;overflow-wrap:anywhere}}
@media(max-width:670px){{main{{padding:22px 12px}}.stats{{grid-template-columns:1fr;gap:6px}}.stats div{{display:flex;align-items:center;justify-content:space-between;padding:10px 14px}}strong{{font-size:23px}}
article{{padding:14px}}input{{width:100%}}select{{font-size:15px}}}}
</style><main><header><div class=eyebrow>拾景　/　独立应用研究　{escape(REVISION[:7])}</div>
<h1>只差一个条件，照片还会被选中吗？</h1><b>{summary}</b></header>
<div class=stats><div>相似负例误报 · 64 条<strong>{old['hard_fp']} → {new['hard_fp']}</strong></div>
<div>正例找回 · 64 条<strong>{old['positive']['recall']} → {new['positive']['recall']}</strong></div>
<div>整对成功 · 64 对<strong>{old['both']} → {new['both']}</strong></div></div>
<p>箭头从原有千问整句检查指向增加逐项核验的方案。每对问题围绕同一张照片，只换一个视觉事实。找回正例且不显示负例才算整对成功。
相似负例误报率下降值的配对 95% 区间为 {ci[0]:.2f} 至 {ci[1]:.2f} 个百分点。</p>
<h2>完整对照</h2><p>首位、前三、召回和相似负例各 64 条，其他无目标 16 条，模糊描述 24 条。各列为命中或误报的条数。按首次展示计算，主动展开不算找回。</p>
{result}<p>整句收紧要求至少一张整句分差达到 2。分项只折叠保留原顺序，分项核验还会把通过核验的照片排到冲突候选之前。</p>
<h2>各类相似负例误报数</h2><p>每类 16 条，数值越低越好。</p>{split}
<h2>在本机要等多久</h2>{timing}
<p>168 次请求中，{cost['triggered']} 次追加分项核验。千问整句共处理 {cost['whole_pairs']} 个图文对，分项额外处理 {cost['extra_pairs']} 个。
分项路径峰值显存 {cost['total_peak']:.0f} MiB。计时含中文编码，预热后共享整句计算，千问首次加载另计 {report['setup']['qwen_ms']/1000:.2f} 秒。</p>
<h2>核对原题和判断依据</h2>
<p>★ 标记指定目标所在的初始位置。整句分差小于 0 时不再核对该图，明确条件分差不高于 −2 时视为冲突。这些分差不能读作概率。模糊线索只参与初筛。</p>
<form onsubmit="return false"><select id=pick aria-label="筛选">{controls}</select><output id=count></output>
<input id=search placeholder="搜索题目或图片编号" aria-label="搜索题目"></form>{cards}
<footer>GQA 真实公开图片，AI 辅助看图编写和核对中文描述，未收集真人查询。只反映本轮图库。协议 dadccb7，确认实现 2764d02。<br>源码 {escape(REVISION)}</footer>
</main><script>const pick=document.querySelector('#pick'),input=document.querySelector('#search');
function filter(){{let n=0;for(const row of document.querySelectorAll('article')){{
row.hidden=!row.dataset.tags.split(' ').includes(pick.value)||!row.textContent.includes(input.value.trim());
if(!row.hidden)n++;}}document.querySelector('#count').value=n+' 条';}}
pick.onchange=input.oninput=filter;filter();</script></html>"""


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    path = p.parse_args().file
    if path.suffix.lower()!=".html" or path.exists():
        p.error("Supply a new HTML filename")
    path.write_text(render(),encoding="utf8")
