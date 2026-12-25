# VLM Token Lab

同一幅图，换一个问题，视觉语言模型应该保留哪些区域？本项目在单卡上研究问题引导的视觉标记筛选、局部特征融合及推理开销。

**当前研究覆盖图片和视频。** 对外观相似、问题响应差异大的邻居，尝试在同一预算内换入另一端。对响应接近的近邻进行加权融合。新的开发实验包含 12 张图片、12 对正放与倒放视频，共 48 个输入。限制换出造成的得分损失后，视频答对数从 6/24 上升到 7/24，仍低于单点筛选的 9/24。目前保留完整的负结果和逐题记录。

- [图像与视频成对保留实验](docs/06-paired-media.md) 包含设计、消融、数据划分与离线回放生成方式。[逐题索引与回答](examples/paired-media/records.json)。
- [LLaVA-1.5 与 GQA 复现说明](docs/replicate.md) 及[预先确定的图像实验设计](docs/05-protocol.md)。旧版主实验保留了部分本地断点，完整统计尚未归档。
- [实验 04 · 注意力头与区域覆盖](docs/04-results.md)。打开 examples/heads/index.html 查看模型实际权重和残差核对结果。

- [实验 03 · 看懂向量和融合](docs/03-results.md) 与[预先固定的实验方案](docs/03-protocol.md)。打开本地 examples/spatial.html，点“试一试”，观察同一布局中融合前后的答案。

- [实验 02 · 从两张图看懂这次对照](docs/02-results.md) 对照第 4、5 张图学习控制变量与结果解读。
- [实验 02 · 评测方案](docs/02-protocol.md) 记录评测前固定的控制条件和指标。

- [第一次实验的读图指南](docs/first-experiment.md) 解释图中两组保留位置的含义。
- [实验计划](docs/plan.md) 记录对照组、评测方法和进入下一阶段的条件。
- [原始记录](examples/probe.json) 包含实际问题、每种方法的回答和保留的位置。

## 只看示例

下载仓库后可直接在浏览器打开 examples/spatial.html 或 examples/paired.html，切换图片和打分方式。可用下面的命令从逐题记录重新生成三次实验的页面，只需 Python 3.12 标准库。

~~~powershell
python -m vlm_lab.report examples/probe.json --output runs/example.html
python -m vlm_lab.paired_report examples/paired.json --output runs/paired.html
python -m vlm_lab.spatial_report examples/spatial.json --output runs/spatial.html
~~~

## 在新电脑复现模型实验

以下命令适用于 Windows PowerShell。使用 Python 3.12 和 NVIDIA GPU。纯 CPU 环境把第一条安装命令中的 cu128 换成 cpu。

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt -i https://pypi.org/simple
& $py -m pytest -q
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

本阶段仅支持单张 512 × 512 合成图、单条问题和无填充提示词。模型原始输入有 64 个视觉位置。固定数量便于公平交换两个问题的选区。自适应方案当前只记录累计注意力达到 65% 时的候选数量，尚未参与生成。视觉位置按原顺序保留，语言模型中的序列位置随之压紧。

## 参考资料

- [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) 用于原型验证，权重遵循上游许可。
- [SparseVLM](https://proceedings.mlr.press/v267/zhang25s.html) 提供文本引导筛选思路。
- [VisionZip](https://doi.org/10.1109/CVPR52734.2025.01843) 是后续拟对比的视觉压缩方法。
- [GQA](https://cs.stanford.edu/people/dorarad/gqa/) 是计划采用的真实图像问答数据集。
