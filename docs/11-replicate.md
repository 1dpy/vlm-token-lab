# 实验 11 复现与核验

从仓库根目录执行。实验方案见 [f7ea3a2](https://github.com/1dpy/vlm-token-lab/commit/f7ea3a2)，推理、汇总和开发集复测在 [e8c5280](https://github.com/1dpy/vlm-token-lab/commit/e8c5280) 固定。独立留出集在此之后运行。对象框与混合系数的联系是事后分析，独立于首要比较。

## 用已归档数据核验

安装 NumPy 后运行以下命令。无需模型、原图或显卡。开发集和留出集分别含 48 和 128 道题，每题有七组输出。程序核查代码摘要、权重、样本隔离、有效区域、融合来源和首标记分布的熵，按图像而非单题进行配对重采样。检查汇总与已归档数值是否相符。

~~~powershell
python -m vlm_lab.fusion_results dev
python -m vlm_lab.fusion_results hold
python -m vlm_lab.fusion_geometry dev
python -m vlm_lab.fusion_geometry hold
~~~

每个划分下的 records.json.gz 保存成对记录。kept 是六个压缩条件共享的格子编号，按补边后的 24 × 24 网格逐行从 0 开始。strict 与 expanded 的三列依次为来源、接收格、未归一化权重。expanded 对应的原始余弦值另存于 cosine。每个接收格把 25% 的混合系数按权重归一化分给来源。scores.csv 每行是一题的一个条件，首标记字段按完整词表计算，文本工具读取 qid 时需保留前导零。geometry.json 记录每题的空间统计，未保存对象框坐标。

归档可根据全量熵、当前熵和等权混合熵复算 JS 散度。归档不含原始图片、题干、参考答案或完整分数向量。仅凭归档无法重做官方标注核对或从原始分数复算概率。以下步骤用于本地完整复核。

## 在本机重新推理

按[图像实验](replicate.md)与[小目标保护实验](10-replicate.md)准备模型、已校验的 GQA 原始数据和实验 10 的额外数据。默认使用 examples/detail/head.json 的 256 个定位权重。下载程序在旧图之后取额外 64 张，分别按图像编号及文件 SHA-256 对照此前的 344 张图，压缩包成员还要通过 CRC 校验。

~~~powershell
python -m vlm_lab.fusion_data
python -m vlm_lab.fusion_study dev
python -m vlm_lab.fusion_results dev --local
python -m vlm_lab.fusion_study hold
python -m vlm_lab.fusion_results hold --local
python -m vlm_lab.fusion_geometry dev --local
python -m vlm_lab.fusion_geometry hold --local
python -m pytest -q
~~~

开发记录与实验 10 的全量、删除和原融合逐题对照。每完成一张图，程序在 runs/fusion 下写入两题、七组、32,064 个候选的首步分数，以及配对记录和数组摘要。每个分数按小端 float32 保存，概率和熵用 float64 计算。中断后再次运行会跳过已完成图像。其他显卡、软件版本或低精度算子可能导致逐位复现失败，保留对应运行目录以便定位。普通复核不要加 --pack，该选项用于将已在本机完整验证的结果写入归档目录。

## 交互演示

~~~powershell
python -m vlm_lab.fusion_report --out runs/fusion.html
python -m vlm_lab.export_demo --with-detail --with-fusion
python -m vlm_lab.studio --open
~~~

第二条命令还需要[视频数据](07-replicate.md)。生成的离线页包含本地图片和题目，用于研究与演示。选择开发集第 1 题可复查餐具案例。实时版使用当前问题前四层的定位结果，默认最多生成 12 个标记。归档为固定评测，最多 6 个标记。第一步的全词表诊断只在归档流程中采集。

若安装了 Node.js、Playwright 和 Edge，以下命令分别核验两个尺寸的离线页与实际 GPU 推理。后者自动启用临时端口并在结束后关闭。

~~~powershell
node tests/fusion_browser.cjs runs/fusion.html
python tests/run_browser.py
~~~
