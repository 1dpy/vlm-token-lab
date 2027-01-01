# R35　复核固定预算下的补选策略

[事先约定](35-protocol.md) · [实验结果](35-results.md) · [R34 的计时定义](34-replay.md) · [运行环境](replicate.md)

## 从脱敏记录核算

从固定提交的源码包解压，在项目根目录、项目 Python 环境中运行。复核和离线网页无需图片、权重或 GPU。

~~~powershell
python -m vlm_lab.r35_results
python -m vlm_lab.r35_flips
python -m vlm_lab.r35_report
python -m pytest -q tests/test_adaptive_retention.py
~~~

打开 `runs/35 自适应选区.html`。先看总差异，再筛选改对或误改，切换同题的另一张图片。页面仅显示数字、回答和选中位置。本机持有原图和清单时可额外运行 `python -m vlm_lab.r35_report --local`，打开 `runs/35 本机选区叠图.html`。后者含题干与本地相对路径，仅在本机使用。实验台的 `/r35` 页面只读，`/r34` 继续使用已验证的实时模型。

### 文件对应关系

- R35 开发阶段记录位于 `examples/retention/` 下的 design.json、dev.json、selection.json、inputs.json。依次为实现摘要、逐题开发分数、开发选择和新图清单。该目录同级的旧 plan.json、summary.json、times.json 和 JSONL 文件属于 R28，保持不变。
- R35 确认阶段单独使用 [examples/retention/r35/](../examples/retention/r35/)。plan 固定实现、样本清单、种子和计时顺序。confirm 按清单顺序给出每张图的 16 个代表、四条路径分数、选区与融合计数。times 保存原始三轮计时。resources 记录建图和峰值显存。summary 汇总配对差、分组、换位、时间及采用条件。
- full、r34、candidate、drop 分别表示同样加速的全量、R34 选区融合、R35 选区融合、R35 选区直接删除。z 按否、是记录分数，只有是的分数更高才选是。idx 按原图 16×16 网格行优先从 0 起编号。counts 为参与融合的删区格数及接收格数。
- scores.delta 的 A-B 是 A 相对 B 的正确率变化，单位为百分点。speed.delta 的 A-B 是 100 × (1 − A 耗时 / B 耗时)，正值代表节时。先按每张图各取三轮中位数，再统计逐图比例的中位数。95% 区间以题对为单位有放回抽样 10000 次，使用 2.5% 和 97.5% 分位数。分组只作描述。
- `python -m vlm_lab.verify_all` 还会重算项目其他历史实验。此过程不重新执行模型。

## 核对原始数据和重新推理

需要 R32 图像开发组、R33、R34 清单和 GQA 合法数据缓存，历史图片与问题用于去重。原始来源和下载说明见 [R33](33-replay.md)。已有完整数据时使用第一条命令离线核对。缺少新图时去掉 --offline，程序只从原始归档读取所需图片。模型为本机 Qwen2.5-VL-3B-Instruct，核对权重文件摘要，NF4 配置和环境同 R34。

~~~powershell
python -m vlm_lab.r35_data --offline
python -m vlm_lab.r35_dev
python -m vlm_lab.r35_study --freeze
python -m vlm_lab.r35_study
python -m vlm_lab.r35_results --build
python -m vlm_lab.r35_flips --build
~~~

原工作目录保留已完成的逐图记录，支持断点续跑。上述命令会核对已封存内容，拒绝覆盖不一致记录。若需从零进行独立硬件复测，在独立的项目工作副本中只带历史记录、原始数据、模型、R35 输入清单和代码，另存本轮开发、确认和计时输出。须将 `runs/r35` 和 `examples/retention/r35` 作为新输出路径，并使用新生成的 design、dev 和 selection。不要用新的时间覆盖原始记录。不同硬件或软件版本的结果应单独报告，当前复核程序会检查 R34 环境。
