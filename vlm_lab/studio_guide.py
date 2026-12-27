"""Create the local demo handout from the browser checks and archived timings."""
import argparse
import base64
from html import escape
import json
from pathlib import Path


def inspect_case(folder):
    """Check the small-object failure against the earlier equal-budget records."""
    from PIL import Image
    from .diagnostics import overlap
    from .gqa import ROOT
    from .results import load
    qid = "04932395"
    case = next(p for p in load(ROOT/"pairs.json") if p["image"]=="2341884")
    q = next(x for x in case["items"] if x["qid"]==qid)
    with Image.open(ROOT/(case["image"]+".jpg")) as image:
        weights = overlap(q["box"], *image.size)
    frozen = next(p for p in load(Path("examples/image-transfer/records.json"))
                  if p["image"]==case["image"])
    modes = next(x for x in frozen["rows"] if x["qid"]==qid)["modes"]
    results = {}
    for name,r in modes.items():
        results[name] = dict(kept=len(r["kept"]), coverage=round(float(weights[r["kept"]].sum())*100,4),
                             prediction=r["prediction"])
    for live,method in (("contrast","joint"), ("adaptive","adaptive"), ("fusion","fusion")):
        record=load(folder/f"rt{live}.json")
        if (record["question"]!=q["question"] or record["original"].lower()!=q["answer"] or
                record["compressed"]!=modes[method]["prediction"] or record["kept"]!=modes[method]["kept"]):
            raise ValueError("The live case differs from the archived image transfer experiment")
    return dict(qid=qid, overlapping_cells=int((weights>0).sum()), results=results)


def build(folder, out):
    def snap(stem,alt,prefix="rt"):
        data=base64.b64encode((folder/f"{prefix}{stem}.png").read_bytes()).decode("ascii")
        return f'<img alt="{escape(alt)}" src="data:image/png;base64,{data}">'

    conversation = ""
    if (folder/"chat-image.png").is_file():
        conversation = (f'<figure>{snap("image","千问对同一幅画面的全量回答和压缩回答","chat-")}'
                        '<figcaption>勾选“同时对比压缩”后，点击回答下的“查看选区”。亮格是保留位置，金线连接同组内参与融合的格子。</figcaption></figure>')
    details=""
    for stem,caption in [
        ("reading","读小字。在识别清单里点一行，框选区域会自动对准原图中的相应文字。"),
        ("location","先问烤箱在哪儿，再问它的门把手在哪儿。编号对应原图上的物体框。"),
        ("scene","梳理场景。对照多个位置，核实左右关系。"),
        ("video","按变化抽取关键帧。点击时间点可跳到原视频，对照动作发生的时刻。")]:
        if (folder/f"chat-{stem}.png").is_file():
            details+=f'<details><summary>{caption}</summary>{snap(stem,caption,"chat-")}</details>'
    stats=json.loads(Path("examples/studio-http/summary.json").read_text(encoding="utf8"))
    audit=json.loads(Path("examples/score-ties.json").read_text(encoding="utf8"))
    video=json.loads((folder/"rtdualmc.json").read_text(encoding="utf8"))
    if video["scores"][1][1] != video["scores"][1][2] or video["compressed"]!="B":
        raise ValueError("The recorded tied example no longer matches this guide")
    initial=stats["cold_ms"]
    repeat=stats["warm_ms"]
    dual=audit["methods"]["dual"]
    full=audit["methods"]["full"]
    case=inspect_case(folder)
    from .temporal_results import ROOT as TEMPORAL,load as load_temporal
    projection=json.loads((folder/"rtprojectmc.json").read_bytes())
    old=next(p for p in load_temporal(TEMPORAL/"revisit")[1] if p["source"]=="1067268403")["rows"][0]
    if (projection["temporal_scales"]!=old["scales"] or projection["links"]!=old["links"]
            or projection["scores"][1]!=old["modes"]["project"]["logits"]):
        raise ValueError("Cross-frame example differs from the research record")
    from .fusion_results import load
    experiment=load(Path("examples/fusion/dev"))[0]["rows"][0]
    if experiment["qid"]!=case["qid"]:
        raise ValueError("Wrong question in fusion example")
    for key,method in (("guard","strict"),("pool","pool"),("local","local")):
        last=json.loads((folder/f"rt{key}.json").read_text(encoding="utf8"))
        if (last["kept"]!=experiment["kept"] or
                last["links"]!=experiment["strict" if key=="guard" else "expanded"] or
                last["compressed"]!=experiment["modes"][method]["prediction"]):
            raise ValueError("Fusion example no longer matches the archive")
    swap=json.loads(Path("examples/region-case.json").read_text(encoding="utf8"))
    trials=list(swap["trials"].values())
    recovered=sum(x["target"]["correct"] for x in trials)
    controls=[y for x in trials for y in x["controls"]]
    (folder/"case.json").write_text(json.dumps(case,indent=2)+"\n",encoding="utf8")
    html=f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>本机实时推理 · 演示指南</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#eff4f4;font:16px/1.75 "Segoe UI","Microsoft YaHei",sans-serif;color:#1b3942}}
main,nav,footer{{width:min(980px,93%);margin:auto}}header{{background:#113642;color:#fff;padding:38px 0 46px}}
header p,header h1{{margin:0}}header h1{{font-size:clamp(26px,4.3vw,38px);line-height:1.35;margin:18px 0 10px}}
header p{{color:#d5ede7}}.eyebrow{{color:#84ded0;letter-spacing:1px;font:600 14px/1.55 "Segoe UI",sans-serif}}
section{{padding:clamp(15px,3vw,32px);margin:20px 0;background:#fff;border-radius:16px;border:1px solid #d7e2e4;break-inside:avoid}}
h2{{margin:0 0 13px;font-size:clamp(19px,3vw,24px);line-height:1.45}}h2 span{{color:#007862;margin-right:12px}}p{{margin:8px 0}}
b{{color:#006955}}.row{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:18px 0}}
.box{{background:#eef5f5;border-radius:10px;padding:17px}}.box:last-child{{background:#e0f5ec}}
img{{width:100%;height:auto;display:block;border:1px solid #dde7e8;border-radius:10px}}figure{{margin:18px 0 0}}
figcaption,small,footer{{font-size:14px;color:#526d76}}figcaption{{margin:7px 0}}
strong{{display:block;font-size:clamp(20px,4vw,33px);font-weight:650;line-height:1.25;color:#105859}}
ul{{padding-left:21px;margin-bottom:0}}li{{margin-bottom:8px}}footer{{padding-bottom:28px}}
code{{font-family:Consolas,monospace;overflow-wrap:anywhere}}.alert{{padding:12px 16px;background:#fff6e6;border-radius:8px;color:#784b19}}
details{{border-top:1px solid #e1e7ee}}summary{{cursor:pointer;font-weight:600;color:#33469a;padding:12px 0}}
@media(max-width:560px){{.row{{gap:6px}}.box{{padding:11px}}body{{font-size:15px}}}}
@media print{{body,header{{background:white;color:#183640}}header p,.eyebrow{{color:#385459}}header{{padding:0}}section{{padding:16px}}}}
</style></head>
<body><header><nav><div class="eyebrow">VLM TOKEN LAB　 /　 本机演示指南</div>
<h1>用中文看图、聊视频，再观察压缩后的变化</h1>
<p>在“自由对话”里连续追问。切到“压缩实验”，就能复查论文使用的模型和方法。</p></nav></header>
<main>
<section><h2><span>01</span>先启动本机程序</h2>
<p>在原电脑的“毕业设计交付”文件夹里双击 <b>01 启动实时推理.cmd</b>。保留启动窗口，在自动打开的浏览器中操作。首次提问和更换模型都需要等待加载。结束后可点击页脚“退出本机服务”。</p>
<p>换电脑时请先解压源码包，按 docs/15-chat.md 安装千问。复现压缩实验还要按 docs/09-studio.md 准备两套基准模型。无显卡时可直接打开 00 实验总览.html 查看离线记录。</p>
<h3>先试试中文连续追问</h3>
<div class="row"><div class="box"><b>图片</b><p>“这是什么吃的？”</p><p>“那它上面有啥配料？”</p></div>
<div class="box"><b>视频</b><p>“画面里什么东西在转？”</p><p>“它们周围是什么环境？”</p></div></div>
<p>顶部选择<b>自由对话</b>。可以直接在输入框里打字，也可以点提示词后改写。按 Enter 发送，Shift + Enter 换行。回答生成时可以停止。新对话、换素材和刷新页面都会清空上文。导出对话可保存文字和实验结果，文件不含原图或视频。</p>
<p>千问最多参考最近十轮，内容过长时会少用几轮。想接着几轮前的问题聊，点那一轮的<b>引用这条</b>。比如先问“底下那行中间的代码是多少”，再问日期，最后引用第一条回答，说“把那串代码再发一遍”。</p>
<h3>看细节和关键帧</h3>
<p><b>图片</b>　默认自动判断提问意图。看屏幕或文档可以选“读小字”，确认物体在哪里选“定位物体”，比较多件物品选“梳理场景”。识别框可能偏离目标，画面有两个同类物体时最好说明左右。点“框选细节”并在图上拖动，先看放大预览再发送。退出局部模式请点“看全图”。</p>
<p><b>视频</b>　自由对话根据画面变化抽取 4 至 16 帧。下方显示实际帧数、选帧理由和时刻，点击缩略图即可跳转。每两帧共用一组选区。模型听不到声音，短暂动作仍可能漏掉。</p>
{details}
<p>想看压缩怎样影响回答，发送前勾选<b>同时对比压缩</b>。千问在同一份素材和相同上文上回答两次。识字与定位只供查看，本轮两组都不读这些辅助结果。第二次在第 16 层后保留约一半视觉标记。两种回答可能长短不同，比较时要同时看内容与耗时。下一轮会沿用全量回答。</p>
{conversation}
<p>下面的例子都在<b>压缩实验</b>中运行，图片用 LLaVA，视频用 SmolVLM2。千问对话的单次结果单独保存。</p></section>
<section><h2><span>02</span>同一张披萨图，问两次</h2>
<p>选择“压缩实验”和“图片”，载入示例，把压缩方法改成“问题响应对比”。依次点“物体位置”和“画面内容”，每次都点一次“运行对比”。在第二条结果中查看“换问对照”。</p>
<div class="row"><div class="box">披萨在画面哪一侧？<strong>217 / 576 格</strong><small>On which side is the pizza?</small></div>
<div class="box">画面中是什么食物？<strong>207 / 576 格</strong><small>What food is in the picture?</small></div></div>
<p>两次都留下 164 格，任一次留下的共有 260 格。两者相除得到 <b>63.1% 的选区交并比</b>。从第一问到第二问移除 53 格、新增 43 格。这个比例描述选区变化，答案对错需要单独核对。</p>
<figure>{snap("both","披萨图片中两个问题的选区对照")}<figcaption>本机运行截图。粉色框只在第一问保留，绿色框只在第二问保留。画面上下的填充区也参与选择。</figcaption></figure>
</section>
<section><h2><span>03</span>被遮住的图块，信息去哪了？</h2>
<p>切回“原图对照”，向下找到“融合细节”。用“上一条”和“下一条”查看来源和接收位置。若邻近的格子外观相似，且对问题的响应接近，模型可把来源格的部分特征留在接收格中。</p>
<figure>{snap("fusionImage","图片内实际发生的局部特征融合")}<figcaption>黄框标出来源，绿框标出接收格。接收格自身权重为 75%，其余 25% 由符合条件的来源格按相似度分享。</figcaption></figure>
<p>如果两个位置外观很像，问题响应却差别大，算法会尝试将两者同时保留，并移出一个低分位置，从而维持预算。</p></section>
<section><h2><span>04</span>视频里为什么要检查两次方向？</h2>
<p>切换到“视频”，选择“旋转方向”和“双向成对保留与融合”，运行对比。算法将同一批抽帧按原序与逆序分别观察，映射回原位置后，任一方向发现较大的响应差异，都会阻止融合。点击八张缩略图检查每帧配额。</p>
<figure>{snap("fusionVideo","风机视频的局部融合记录")}<figcaption>这段视频从 512 个视觉标记中保留 {video["count"]} 个。抽样时只使用画面，不能依赖音频作答。</figcaption></figure>
<p class="alert">这个例子中，未压缩和压缩后都输出 B。但压缩后 B 和 C 的得分同为 {video["scores"][1][1]}，程序按选项顺序取 B。向老师演示时应指出这个并列。</p>
<p>留出集的 144 道视频题中，未压缩答对 {full["correct"]} 题，双向压缩答对 {dual["correct"]} 题，其中有 {dual["ties"]} 题最高分并列。样本尚不足以证明双向压缩稳定提高准确率。</p></section>
<section><h2><span>05</span>重复提问能节省多少等待？</h2>
<p>在同一视频中再点“自由短答”，保留复用选项。检查底部是否提示复用了八帧，再取消勾选重新提问。只要换了问题，仍会重新计算选区和答案。</p>
<div class="row"><div class="box">不复用素材<strong>{initial:.1f} ms</strong></div><div class="box">复用同一素材<strong>{repeat:.1f} ms</strong></div></div>
<p>数值来自本机 12 对开发视频共 {stats["clips"]} 个版本的选择题接口测试，每种条件各跑 {stats["rounds"]} 轮。模型已加载，计时包含文件传输、解码或复用、两组回答、预览生成或复用和接收结果，未计入页面绘图。每个版本先取中位数，再对版本取中位数。</p>
<p>有 {stats["identical"]} 个版本在各轮中都保持答案、选项得分、抽帧时间、选区、替换与融合记录一致。这里比较同一套推理流程是否复用素材，单次压缩仍有额外计算成本。</p></section>
<section><h2><span>06</span>模型答错时，回到画面找线索</h2>
<p>回到披萨图片，选择“桌上物品”和“问题响应对比”。这次问的是餐具放在什么上面。未压缩模型回答 <b>Table</b>，与标注相符。压缩后回答 <b>Pizza</b>。选择“原图对照”，观察图像左上角。</p>
<p>餐具标注框与 {case["overlapping_cells"]} 个网格相交。保留 200 格时，自适应删除覆盖了标注框面积的 {case["results"]["adaptive"]["coverage"]:.2f}%，问题响应对比组合覆盖了 {case["results"]["joint"]["coverage"]:.0f}%。两者都未答对。实验 08 的六个相同预算条件也都回答 Pizza。</p>
<figure>{snap("utensil","餐具问题压缩前后回答与保留区域")}<figcaption>这是开发集中的真实失败案例。下一步固定 200 格预算，单独检查补回餐具位置能否改变答案。</figcaption></figure>
<p>为分开考察选区和融合，下面只用不做融合的问题响应单点筛选。取出 12 个位置，换入餐具框对应的 3 × 4 格，或换入别处同样大小的区域。每组对照移出的位置完全相同。</p>
<div class="row"><div class="box">补回餐具区域<strong>{recovered} / {len(trials)} 次</strong><small>恢复 Table</small></div><div class="box">补回其他区域<strong>{sum(x["correct"] for x in controls)} / {len(controls)} 次</strong><small>恢复 Table</small></div></div>
<p>同一题用了三种移出方案，每种都检查七个对照区域。标注框只用于追查这道错题，在线推理无法提前知道餐具在哪。这个结果支持继续研究如何保住小物体，不能据此说整套算法的准确率已经提高。</p>
<p><b>试试自动保护。</b> 保留这道餐具题，先选“画面优先”，再选“小目标保护”。第二种方法会在 200 格中预留 50 格，蓝色角标显示预测的位置。它仍然错过了左上角的餐具。要检查其他图片的表现，请在实验 10 的离线对照页选择“改对”和“改错”。</p>
</section>
<section><h2><span>07</span>更多图块参与融合后，答案会变吗？</h2>
<p>保留餐具问题，依次选择“小目标保护”“扩大融合”和“局部补偿”。三组保留相同的 {experiment["k"]} 格。扩大范围后，来源从 {len(experiment["strict"])} 格增加到 {len(experiment["expanded"])} 格。局部补偿还会调整文字对视觉格的注意力，三次压缩回答仍然都是 Pizza。</p>
<figure>{snap("local","局部补偿中的来源与接收图块")}<figcaption>余弦相似度只描述视觉特征的相似程度。分配权重还要考虑距离和问题响应差。当前来源占比是把全部来源权重归一化后，再乘以 25%。</figcaption></figure>
<p>打开实验 11 的离线页，选择“开发复测集”的第一题，可以看到七组分数。要看全部新样本，切回“独立留出集”，在页底比较方法，并展开“事后分析”。</p>
</section>
<section><h2><span>08</span>一次跨帧融合改变了什么？</h2>
<p>切回风机视频，使用“旋转方向”问题。先运行“双向成对保留与融合”，再运行“跨帧投影”。两者都保留 {len(old["kept"])} 格，跨帧连接共 {len(old["scales"])} 条。点击各帧查看接收位置，找到标有“跨帧相邻”的记录。</p>
<figure>{snap("projection","跨帧连接和投影后保留的特征差")}<figcaption>残差长度表示两格特征差的大小。若两格空间位置相同，该条跨帧更新归零。这个百分比不能解释成答案正确的概率。</figcaption></figure>
<p>在实验 12 离线回放页选择“新视频”，筛选“改变答案”。第 27 题一开始看似被投影改对。展开“检查并列与末层打分精度”后，可见提高末层精度时，两组均答对。再检查第 378 题及第 424 题，两种精度下分别保留了一次改对和一次改错。</p>
</section>
<section><h2><span>09</span>换成自己的素材</h2>
<ul><li>图片用 JPEG、PNG 或静态 WebP，最大 8 MB。视频用 MP4、MOV 或 WebM，最大 32 MB，最长 60 秒，建议 720p，最多 2000 帧。自由对话至少 4 帧，压缩实验至少 8 帧。</li>
<li>自由对话可以用中文提问。压缩实验建议使用简短英文。视频选择题将每个选项单独写一行，依次用 A.、B. 等开头，在点号与选项文字之间留一个空格。</li>
<li>更换文件前，可点击“保存本次记录”。导出的 JSON 含当前问题和推理结果，不含原图或视频。</li></ul></section>
<section><h2><span>10</span>用同一道视频选择题检查推理加速</h2>
<p>在压缩实验中载入视频示例，选择一道带字母选项的问题，压缩方法选“跨帧投影”。取消“重复提问时复用当前素材的特征”，先运行一次并保存记录。勾选“视频选择题使用 CUDA 图重放”，保持问题和方法不变，再运行两次。</p>
<p>第一次启用会核验模型并建立计算图，可能等待更久。后一次查看结果区的建图提示，再比较两种设置下的选项得分、保留格和融合连接。问题长度超出已核验范围时，相应步骤自动走原流程。自由短答和图像沿用原流程。</p>
<p>演示页同时计算全量与压缩回答，还包含解码和页面传输。要比较单个方案的速度，打开“13 视频推理加速与一致性实验”，在“逐个视频对照”中分别选择原版投影和优化全量作为参照。</p></section>
</main><footer>VLM Token Lab　·　RTX 4060 Laptop GPU　·　本机研究与答辩演示材料</footer></body></html>"""
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(html,encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=Path("runs/studio-browser"))
    p.add_argument("--out",type=Path,default=Path("runs/02 实时推理演示指南.html"))
    args=p.parse_args()
    build(args.folder,args.out)
