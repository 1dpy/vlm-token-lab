# VLM Token Lab

同一张图换一个问题，哪些区域应该留下？视频倒放后，哪些相似画面仍值得区分？本项目在一张 RTX 4060 Laptop GPU 上研究问题引导的视觉标记压缩与局部特征融合。用 LLaVA 和 SmolVLM2 做压缩对照，另用千问、目标检测和轨迹分析实现中文交互。

## R22　固定方法后换一批数据

| 实验 | 对照与结果 | 怎么看 |
| --- | --- | --- |
| GQA，48 张新图、96 题 | 全量 75，第 4 层融合 72，第 16 层删除与融合各 75 | 同一选区延后压缩改对 5 题、改错 2 题。删除与融合的生成序列逐题相同 |
| MVBench 动作辨别，200 段 | 全量 253，等距删除 257，按问题删除 280，投影融合 281，均为 600 次作答 | 每题轮换三次选项。保留 176/512 格时，主要差别来自问题筛选 |
| MVBench 运动计数，192 段 | 176 格投影单次答对 41 题，四次按内容对齐后答对 46 题 | 增幅的区间包含零，保留单次作答 |
| GQA 多人动作，128 张新图、152 题 | 首框 88 → 91。同样展示 312 个框，命中 109 → 120 题 | 边界校准改善首框，候选重排主要改善备选 |
| MVBench 合成方向，160 段 | 光流提示加千问 64，结合目标轨迹 141 | 自然场景的 41 道复测题来自 22 个旧视频，19 → 24，单列为诊断 |

查阅[数据重叠、压缩率、消融与复现](docs/22-audit.md)和[逐题排序与方向判断](docs/21-results.md)。轨迹直接读数属于交互功能，单独计分。下文保留各阶段的实验条件和失败结果。

## 实验 17 至 20　按问题查找画面与同类物体

**按动作找人。** 在“多人示例”问“坐着的男人在哪里？”，切换关节线核对姿态。旧题回看从 7/17 到 10/17。固定规则后在另外 64 张图上，首框从 44/74 到 46/74，另有 8 题只在备选中命中。[查看候选排序与失误](docs/20-results.md)

**中文视频问答。** “按时间对照”用分镜核对状态与先后，用视频和运动线索核对方向。100 道无选项主问题中完整正确从 46 到 51，另 36 道时间相关题从 14 到 20。其中方向仍只答对 6/16。由 AI 按事实要点评分，25 道简单场景追问单列。两项独立复测的差值区间均包含零。[复算记录与复核方法](docs/20-results.md#中文自由问答)

**保留时间参照。** 在 160 道 MVBench 动作时段题上，原问题选帧答对 54 道，等距八帧答对 67 道。四段各取两帧答对 58 道，结合整段匹配变化和千问投票后答对 78 道。仅用预览统计答对 76 道。[查看消融与局限](docs/19-results.md)

**局部放大。** 试试“戴红帽子的男人在哪里？”和“那拿着球拍的呢？”。上一轮追加的 48 张图中，属性定位首框从 47/81 提到 51/81，其中小目标从 15/31 提到 18/31，当时的动作题为 7/17。[核对上一轮记录](examples/attribute/confirm-summary.json)

另有“按问题找画面 · 等距作答”模式，点击检索帧可跳转，另看模型实际用于作答的等距帧。在 120 段局部动作视频上，原问题选帧把目标时段内的帧占比从 33.33% 提高到 53.85%。若把这些画面直接用于回答时间位置，160 题中少答对 13 题。

图片中支持“从左数第二个”和“右上角那个”等追问。在 96 张新图的 235 个同类目标上，同样给出序号时，首框命中从 63 个增加到 84 个。仅说类别时，另一组 128 张新图从 72 个增加到 73 个。[实验结果与复现](docs/18-results.md) · [在实验台试用](docs/15-chat.md)

## 压缩实验　什么时候压缩，筛选要花多少时间

| 模型与输入 | 全量 | 原方案 | 改进方案 |
| --- | --- | --- | --- |
| GQA 图像，256 题 | 197 题，512.75 ms | 第 4 层融合，185 题，336.79 ms | 第 16 层融合，197 题，408.49 ms |
| 追加 32 张图像，64 题 | 46 题 | 43 题 | 46 题 |
| TempCompass 视频，500 题 | 261 题，159.39 ms | 双向投影，255 题，191.13 ms | 单次探测加邻接表，260 题，147.73 ms |

表中列出答对数和同轮时延中位数。图像取 8 题各 3 轮，视频取 12 题各 8 轮，均从解码后的输入开始。视频的配对耗时降幅中位数为 7.55%。[查看逐项对照、适用条件与复现步骤](docs/14-replicate.md)。

## 快速核查

在仓库根目录准备 Python 3.12 和 [项目依赖](requirements-media.txt)。使用已有环境运行以下命令，无需下载模型或原始媒体。

~~~powershell
python -m vlm_lab.verify_all
python -m vlm_lab.refine_report
~~~

第一条命令从数值记录执行 25 项检查，第二条生成实验 14 的 `runs/refine-report.html`。生成页面时不需要显卡。核对原始题目与标准答案、重新运行模型时，按对应的复现说明准备数据和权重。

[从问题找到实验记录、实现文件与复测入口](docs/guide.md)

## 本机交互演示

在仓库根目录双击 `start-studio.cmd`，或运行 `python -m vlm_lab.studio --open`。浏览器和模型都在本机运行。

**[选帧与定位复测](docs/17-results.md)**　用 182 条原片的 818 道题对照三种抽帧方式，固定八帧、按内容自适应和同帧数等距抽样分别答对 649、645、641 题。三种方式都可在视频对话里选择。另用 128 张图测试中文物体名定位，加入 Grounding DINO Tiny 后，首框 IoU 达到 0.50 的图像从 72 张增至 78 张。两项评测的配对差区间均包含零。运行 `python -m vlm_lab.chat_results` 可复算数值。

- **[自由对话](docs/15-chat.md)**　安装千问后默认打开。视频随画面变化选取 4 至 16 帧，可点击关键帧跳到原片。图片支持识别小字、物体定位、框选局部和场景分析。输入中文即可追问，也可以引用指定轮次。勾选“同时对比压缩”，查看两份回答和选区。使用 Qwen2.5-VL-3B-Instruct，语言部分按 NF4 载入。[抽帧、读字与定位检查](docs/16-checks.md)
- **[压缩实验](docs/09-studio.md)**　用 LLaVA 和 SmolVLM2 复现原来的对照，比较换问题后保留区域的变化，逐格检查替换与融合。上表中的结果和下面的缓存测试都来自这两套实验模型。

同一视频连续提问时，系统复用抽帧、视觉特征和通用提示下的注意力，每个问题重新选区。12 对开发视频共 24 个版本，每个版本实测三轮。模型预热后，本机接口返回压缩前后两组答案和预览的中位耗时从 830.5 ms 降至 213.7 ms。72 次成对核对中，答案、选项分数、保留位置和融合关系全部一致。此处衡量重复提问的缓存收益。[计时范围、失败的合批尝试与并列得分复查](docs/09-studio.md#重复提问的代价)。

## 历史对照 13　保留四次探测时的执行优化

在八帧选择题上用 CUDA 图重放固定计算步骤。逐源轮换五种配置，共 300 次测量。投影路径预热后时延中位数从 296.11 ms 降至 181.11 ms，按视频配对降低 38.6%。同等执行优化下全量模型为 156.54 ms，投影仍多用 15.0% 时间。首轮发现一处候选分数差异，保留原记录并恢复完整前缀归一化，重新检查三个数据分组。

[实验 13 的同条件对照](docs/13-results.md) · [原始计时](examples/replay/fresh/latency.csv) · [复核与使用](docs/13-replicate.md)

## 冗余信息融合与注意力补偿

在相同选区内扩大融合范围，根据空间距离、特征相似度与问题响应差给来源分配权重，再用接收格的来源权重之和调整文字对视觉格的注意力。通过七组对照区分选区、特征融合、数值路径和注意力补偿的作用。

在新取的 64 张图、128 道题上，六个压缩组平均保留 187.17 / 576 格。原融合、扩大融合和局部补偿分别答对 100、98、100 题。局部补偿纠正了扩大融合引入的两道错答，与原融合的最终生成序列逐题相同。相对原融合，首标记分布与全量模型的平均 JS 散度由 0.005931 降至 0.005208 nat，下降 12.19%。该结果衡量首步分布，答题准确率持平。

[实验 11 结果与案例](docs/11-results.md) · [预设条件](docs/11-protocol.md) · [七组逐题记录](examples/fusion/hold/scores.csv) · [数据复核及演示](docs/11-replicate.md)

## 小目标保护

从 LLaVA 前四层的 128 个注意力头中提取问题词响应，拟合 256 个共享权重，用于在原预算内优先保留可能包含目标的位置。拟合用 128 张 GQA 图像，运行时只需要图片和问题。

在另外 64 张图的 128 题上，平均保留 180.30 / 576 个视觉标记，第四层后减少 68.70%。与相同预算的画面优先组相比，59 道小目标题的平均对象框覆盖率从 73.93% 提高到 82.73%，完全漏选从 2 题降到 0 题。全部题目答对数从 94 增至 95，未压缩答对 96 题。准确率差的区间包含零，关闭融合也没有改变这批题的生成结果。

[实验 10 结果与消融](docs/10-results.md) · [预设方案](docs/10-protocol.md) · [可复核的逐题数据](examples/detail/hold/scores.csv) · [重新训练与生成交互报告](docs/10-replicate.md)

## 图像问答

|LLaVA-1.5-7B · GQA 留出子集|后续层平均视觉标记|答对 / 256|两题全对 / 128|复测首标记中位数|
|---|---:|---:|---:|---:|
|未压缩|576|197|74|627.5 ms|
|VisionZip 重实现|185|184|61|315.2 ms|
|固定数量问题筛选|185|188|67|353.1 ms|
|自适应删除|185.20|187|64|380.0 ms|
|自适应融合|185.20|185|63|382.0 ms|

图像分支在第 4 层后收缩序列和键值缓存。自适应融合比未压缩少保留 67.85% 视觉标记，复测首标记中位时延下降 39.13%，准确率下降 4.69 个百分点。相对只删除，融合改错 2 题，没有新增答对题。[查看两道错题和全部七种条件](docs/05-results.md)。

[实验 08 · 成对保留迁移至 LLaVA](docs/08-transfer-results.md) 使用另外 24 张开发图，按相同预算比较六种条件。换问题后的平均选区交并比由 93.60% 降至 66.56%，题干对象框覆盖率由 55.92% 升至 62.18%。组合方法与原方法都答对 33/48。该开发结果与上方留出集分开报告。

[小物体漏选案例](docs/09-studio.md#固定-200-格只交换-12-格) 在同一张开发图上固定 200 格预算，检查餐具问题为何答错。换回目标区域的 12 格后，三种替换方案都恢复了正确答案，七个其他位置的对照窗口均未恢复。目标区域由标注定位，只用于事后诊断。

## 视频问答

### 跨帧融合中的时间变化

固定双向选区后，从跨帧传入的特征差中移除与接收格局部时间变化平行的分量。通过关闭跨帧、等长缩放等对照区分来源、方向与扰动幅度。120 个新视频共 500 道题，最终作答平均保留 175.98 / 512 个视觉标记。原双向和跨帧投影都答对 255 题，未压缩答对 261 题。7 道分歧题中有 6 道涉及并列最高分。仅将末层点积改用双精度复算后，两组仍各答对 255 题，出现分歧的题数变成 4 道。

在 12 个视频各重复三轮，投影组中位耗时 294.47 ms，未压缩组 208.11 ms。双向探测及选区计算增加了准备时间。本轮未测得加速。

[实验 12 结果](docs/12-results.md) · [预设条件](docs/12-protocol.md) · [逐题记录](examples/temporal/fresh/scores.csv) · [精度与耗时复核](docs/12-replicate.md)

### 正放与倒放配对实验

将同一段视频的帧特征分别按正向和反向阅读，对齐两次的问题响应。任一方向有明显差异时尝试保留两个相似图块，仅在两个方向都接近时融合。按源视频划分开发集和留出集，避免同一视频的不同版本跨集合。

|SmolVLM2-256M · TempCompass 留出集|平均视觉标记|答对 / 144|两边全对 / 72|复测首标记中位数|
|---|---:|---:|---:|---:|
|未压缩|512|53|1|190.8 ms|
|单向成对保留与融合|179.24|53|3|210.5 ms|
|双向成对保留与融合|179.24|56|3|229.7 ms|

双向策略将回答阶段的视觉标记减少 64.99%，额外探测仍会增加总时延。相对未压缩的准确率差为 +2.08 个百分点，按源重采样的 95% 区间为 [−4.17, +7.64]。当前样本不足以证明稳定提分。

- [实验 07 · 视频留出集结果](docs/07-video-results.md) 收录十种条件、两轮计时、失败案例与填充区分析。[事先固定的方案](docs/07-video-protocol.md) · [生成交互回放](docs/07-replicate.md) · [逐题记录](examples/video-test/scores.csv)。

- [图像与视频成对保留实验](docs/06-paired-media.md) 包含设计、消融、数据划分与离线回放生成方式。[逐题索引与回答](examples/paired-media/records.json)。
- [LLaVA-1.5 与 GQA 复现说明](docs/replicate.md) · [预先确定的图像实验设计](docs/05-protocol.md) · [图像逐题记录](examples/gqa/scores.csv)。

## 离线演示

按[图像](docs/replicate.md)和[视频](docs/07-replicate.md)说明安装依赖并准备本地数据后，运行 `python -m vlm_lab.export_demo`，打开 `runs/showcase/00 实验总览.html`。可切换同一张图的两个问题，比较删除与融合，也可播放视频的正放与倒放帧，检查哪些相似位置被保留。无需在线接口。模型、原始素材及带有题干的回放网页均不上传。

完成[实验 10](docs/10-replicate.md)、[实验 11](docs/11-replicate.md)及[实验 12](docs/12-replicate.md)的数据准备后，运行 `python -m vlm_lab.export_demo --with-detail --with-fusion --with-temporal --with-replay`，可在本机生成总览和六个离线回放。单独运行 `python -m vlm_lab.replay_report` 可从归档生成速度对照页。

## 早期实验
- [实验 04 · 注意力头与区域覆盖](docs/04-results.md)。打开 examples/heads/index.html 查看模型实际权重和残差核对结果。

- [实验 03 · 看懂向量和融合](docs/03-results.md) 与[预先固定的实验方案](docs/03-protocol.md)。打开本地 examples/spatial.html，点“试一试”，观察同一布局中融合前后的答案。

- [实验 02 · 从两张图看懂这次对照](docs/02-results.md) 对照第 4、5 张图学习控制变量与结果解读。
- [实验 02 · 评测方案](docs/02-protocol.md) 记录评测前固定的控制条件和指标。

- [第一次实验的读图指南](docs/first-experiment.md) 解释图中两组保留位置的含义。
- [实验计划](docs/plan.md) 记录对照组、评测方法和进入下一阶段的条件。
- [原始记录](examples/probe.json) 包含实际问题、每种方法的回答和保留的位置。

### 只看合成样本示例

下载仓库后可直接在浏览器打开 examples/spatial.html 或 examples/paired.html，切换图片和打分方式。可用下面的命令从逐题记录重新生成三次实验的页面，只需 Python 3.12 标准库。

~~~powershell
python -m vlm_lab.report examples/probe.json --output runs/example.html
python -m vlm_lab.paired_report examples/paired.json --output runs/paired.html
python -m vlm_lab.spatial_report examples/spatial.json --output runs/spatial.html
~~~

### 在新电脑复现合成样本实验

以下命令适用于 Windows PowerShell。使用 Python 3.12 和 NVIDIA GPU。纯 CPU 环境把第一条安装命令中的 cu128 换成 cpu。

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt -i https://pypi.org/simple
& $py -m pytest -q tests/test_compression.py tests/test_paired.py tests/test_spatial.py tests/test_heads.py tests/test_report.py
~~~

下列命令默认从 ModelScope 下载指定的模型文件并校验摘要，模型权重约 513 MB。也可为下载命令添加 --source huggingface 从原站下载。模型文件不纳入版本管理。

~~~powershell
& $py -m vlm_lab.download
& $py -m vlm_lab.probe --model models/smolvlm --count 32 --output runs/probe.json
& $py -m vlm_lab.report runs/probe.json --output runs/report.html
~~~

运行实验 02。调试时可在第一条命令末尾加 --limit 2，只跑前两张图。第二条命令会生成离线页面及同名的 .summary.json 汇总。

~~~powershell
& $py -m vlm_lab.paired --model models/smolvlm --output runs/paired.json
& $py -m vlm_lab.paired_report runs/paired.json --output runs/paired.html
~~~

运行实验 03。调试时在第一条命令末尾加 --layouts 1 可只运行一个布局的大小两张图。默认固定 24 种布局。每题分别生成未压缩和八种压缩对照的答案。

~~~powershell
& $py -m vlm_lab.spatial --model models/smolvlm --output runs/spatial.json
& $py -m vlm_lab.spatial_report runs/spatial.json --output runs/spatial.html
~~~

## 早期合成图原型的实现边界

| 文件 | 功能 |
| --- | --- |
| vlm_lab/compression.py | 固定数量或累计注意力筛选，邻域匹配和特征融合，图像占位符同步缩短 |
| vlm_lab/probe.py | 提取问题对应的注意力，执行原始生成、全量回放、仅筛选、融合、交换选区 |
| vlm_lab/report.py | 将保存的 JSON 转成可切换实验条件的离线页面 |
| vlm_lab/paired.py | 生成颜色与方位平衡的题对，按词选择、分区、交换选区并生成回答 |
| vlm_lab/paired_report.py | 从原始输出重算答对数、选区重合与目标覆盖，生成实验 02 的页面 |
| vlm_lab/spatial.py | 随机布局、配对尺寸、注意力差值打分、分区配额与融合去向 |
| vlm_lab/spatial_report.py | 布局级成对重采样、答题变化统计、可交互网格 |
| tests/test_compression.py | 检查输入、排序、融合权重、位置一致性和 CPU/GPU 数值一致性 |

早期原型只使用单张 512 × 512 合成图、单条问题和无填充提示词。模型原始输入有 64 个视觉位置。实验 01 至 03 只记录自适应预算候选数量，后续真实图像和视频实验已经把自适应选择接入实际推理。

## 参考资料

- [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) 用于原型验证，权重遵循上游许可。
- [SparseVLM](https://proceedings.mlr.press/v267/zhang25s.html) 提供文本引导筛选思路。
- [VisionZip](https://doi.org/10.1109/CVPR52734.2025.01843) 用于图像压缩基线对比。
- [GQA](https://cs.stanford.edu/people/dorarad/gqa/) 提供真实图像问答数据。
- [SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-256M-Video-Instruct) 和 [TempCompass](https://aclanthology.org/2024.findings-acl.517/) 用于视频时序对照。
