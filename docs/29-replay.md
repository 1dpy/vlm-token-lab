# R29 复算与演示

[确认方案](29-protocol.md) · [结果与局限](29-results.md) · [环境说明](replicate.md)

## 数值复核

在仓库根目录、项目 Python 环境中运行。前四项不需要 GPU、原始视频或权重。浏览器测试另需 Node、Playwright 和 Edge。

~~~powershell
python -m vlm_lab.r29_results
python -m vlm_lab.r29_check
python -m vlm_lab.r29_report
python -m pytest -q
python -m vlm_lab.verify_all
node tests/r29_report.cjs
~~~

打开 runs/29 回答正确性与证据归因.html。切换未见题干、去掉删区统计、错配视频等对照。对同一题观察 A、B、C 的得分和选项轮换结果。原顺序平分取靠前选项。跨轮次比较先还原到原选项，按未舍入分数统计。

examples/correctness 下的 plan.json 固定来源与程序摘要，training.json 含拟合摘要、开发分数与选择，diagnostic.json 为另一基座的开发记录。video.jsonl 按视频保存配对原分、轮换分与答案编号，times.json 保存 300 次计时。summary.json 由上述数据生成。r29_check 独立核对原归档及配对计数。该命令固定了原计划摘要，输入或环境改变的复现实验请另外存档，不应覆盖原记录。

## 实际推理

本机实验采用 RTX 4060 Laptop GPU、PyTorch 2.8.0+cu128、Transformers 4.56.2。使用新目录，先按环境说明准备依赖。以下流程会下载视频模型与两组原始数据。训练文件和验证文件分别从 Perception Test 官方归档按范围请求，实际视频约 7.2 GB，另需帧缓存、标注和模型空间。历史结果只需要仓库已附的数值。

~~~powershell
python -m vlm_lab.get_video
python -m vlm_lab.r29_data
python -m vlm_lab.r29_cache
python -m vlm_lab.r29_fit
python -m vlm_lab.r29_data --test
python -m vlm_lab.r29_study --freeze
python -m vlm_lab.r29_study
~~~

第一阶段的 r29_fit 在 runs/r29/private.npz 写入本地参数。复现可选较大基座诊断时，另按环境说明准备 Qwen 的量化依赖及已校验模型，运行 python -m vlm_lab.r29_backbone。训练和主推理无需该模型。完整重建归档同时需要上述开发诊断。仅在单独副本运行 python -m vlm_lab.r29_results --build，随后运行 python -m vlm_lab.r29_check --local 核查与原计划相同的本地数据。实测时间会波动，环境、权重或记录若改变应报告差异。近似副本筛查用 python -m vlm_lab.r29_audit，另需 R26 至 R28 原帧缓存，结果在 runs/r29/screen.json。

## 实验台

运行 python -m vlm_lab.studio --open，进入压缩实验，选择视频和“候选答案重评分 · R29”。用一行英文问题，下面分别给三行选项，如下所示。

~~~text
Where is this?
A. A field
B. A classroom
C. A library
~~~

原始分数、每项修正以及分差门控会显示在结果面板。取消只运行候选重评分可以与全量对照。下载的 JSON 带当前提交号。网页显示的是现场运行时间，受模型预热、媒体复用和计算图构建影响。正式比较只用确认组的独立计时路径。

公开副本不含学习参数。请先完成拟合，实验台按原始参数摘要检查。本机已有参数时可直接使用。保留原有通用入口及 R28 对照，中文自由对话沿用独立模型。需要回看 R28 时可直接打开 1ef09b5 的代码副本。
