# R36　如何复核空间关系保护

[采用条件与抽样约定](36-protocol.md) · [实验结论](36-results.md) · [R34 加速基线](34-replay.md) · [R35 历史对照](35-replay.md) · [环境](replicate.md)

## 在源码包中复算

在项目根目录使用项目 Python 环境。下面的数值复算和报告生成无需图片、GPU 或权重。

~~~powershell
python -m vlm_lab.r36_results
python -m vlm_lab.r36_audit
python -m vlm_lab.r36_stability
python -m vlm_lab.r36_report
~~~

用浏览器打开 `runs/36 空间关系保护.html`。切换横向、纵向和位置组，再选择改对、误改或未变，比较最终选区。绿色保护格是待保留的视觉位置，不表示人工标出的物体框。只有本机备有合法原始数据和清单时才可运行 `python -m vlm_lab.r36_report --local`，打开 `runs/36 本机空间证据.html`。本机页面含题干和本地相对路径，不随公开源码或交付压缩包分发。

## 数字与文件对应

[examples/axis](../examples/axis/) 中 design 记录协议和算法摘要，dev 记录固定方法在原开发图上的推理核对。R34 原分数读自上轮 dev，未重跑同一批基线。inputs 记录候选池规模、隔离检查、分组、文件摘要和答案标签，spans 记录内容词分组数。plan 在确认推理之前固定代码、输入、计时图片和轮换顺序。confirm 为逐图四组记录，times 为三种方法的三轮毫秒数，resources 为建图耗时和显存，summary 为统计结果。

- 分组编号 0 至 9 按顺序对应上方、下方、左侧位置、右侧位置、上部位置、下部位置、左方关系、右方关系、属性对照和物体对照。主组编号为 0、1、6、7。相同组号与标签组成一个重抽层。每图只有一道题，方向和参考标签只参与抽样及评测，模型本身根据原始题干确定适用规则。
- full、r34、roles、axis 分别表示优化全量、原选区融合、分段但不强制两侧名额、分段并保护两侧。z 按否、是排列，相等时判否。idx 为 16×16 网格从零开始按行排列的保留位置，anchors 是固定分区代表，slots 为优先名额。两段同选一格时先取并集，再用题干响应补足。counts 为参与融合的删区格与接收格数量。
- delta 的 A-B 在正确率中表示 A 减 B，单位为百分点。p 为只依赖改对和误改次数的双侧精确 McNemar 检验值。计时中 A-B 表示 100 × (1 − A 耗时 / B 耗时)，正值为节时。每图先取三次中位数，再按图计算相对变化。置信区间都为分层、配对、有放回重抽 10000 次的 2.5% 和 97.5% 分位数。主组预设比较是 axis-r34，其他分组和对照作为解释。

## 从原始数据核对或重做

需要 GQA 的 val_balanced 原始标注、相应历史分区和图像缓存以及本机千问 3B NF4 环境。历史数据准备顺序见 R33 至 R35 的复核文档。R36 读取官方 GQA 图像归档中所需图片。已有完整本机缓存时使用 --offline，只复核包含近重复筛除在内的顺序和指纹。在具备使用权限的新目录中，缺图时去掉 --offline 即可按需读取。

~~~powershell
python -m vlm_lab.r36_data --offline
python -m vlm_lab.r36_dev
python -m vlm_lab.r36_study --freeze
python -m vlm_lab.r36_audit --sources
python -m vlm_lab.r36_study
python -m vlm_lab.r36_results --build
python -m vlm_lab.r36_stability --build
python -m vlm_lab.r36_audit
~~~

原工程会从逐图文件继续，拒绝覆盖不同的锁定结果。如要做新的硬件复测，请另建工作副本，保留历史 R35 及更早数据，用空的 examples/axis 和 runs/r36 保存新输出。启动前确认硬件和软件与 R34 匹配。若要在其他环境测量，应单独标注设备和依赖，不能用异机时间替换这里的结果。归档时间只反映本机预热、单图及首步分数的计算过程。

## 自动化测试

~~~powershell
python -m pytest -q
python -m vlm_lab.verify_all
node tests/r36_report.cjs
~~~

浏览器检查使用 Playwright 与本机 Edge，先生成 36 号离线报告。`python -m vlm_lab.studio --open` 可打开实时实验台。HTTP 的 /r36 为只读复核页面，/r34 为实时加速页面。
