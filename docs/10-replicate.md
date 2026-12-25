# 实验 10 复现顺序

[实验方案](10-protocol.md)在 76a8190 提交。运行目录为仓库根目录。原始图片、题干、标注框和网页演示只在本地生成。

## 只复算汇总

安装 NumPy。以下命令只读取已存档数据，不启动推理。程序核对图像划分、每题保留格、同选区消融、融合链及另一问预留格的对应关系。归档不含标注，复算时使用归档的逐题判分和面积。完整核验请准备数据后追加 --local。

~~~powershell
python -m vlm_lab.detail_results examples/detail/dev runs/review-dev
python -m vlm_lab.detail_results examples/detail/hold runs/review-hold
git diff --no-index examples/detail/hold/summary.json runs/review-hold/summary.json
~~~

## 重新推理

沿用[图像环境](replicate.md)和已校验的实验 05 数据。原有 152 张图片及 pairs.json 不会被改写。新增图片位于 data/gqa/detail。每张图片按 ZIP 成员的 CRC 核验，再与归档 SHA-256 对照。主结果使用归档权重，重训权重单独保存在 runs/detail/head.json。检查依赖和模型后再运行。

~~~powershell
python -m vlm_lab.detail_data
python -m vlm_lab.fit_detail
python -m vlm_lab.detail_study dev --out runs/repeat10-dev
python -m vlm_lab.detail_study hold --out runs/repeat10-hold
python -m vlm_lab.detail_results runs/repeat10-hold runs/review10 --local
python -m pytest -q tests/test_detail.py
~~~

默认使用 examples/detail/head.json。使用自己重新拟合的权重时，推理和复算命令均加 --head runs/detail/head.json，同时另选空的输出目录。数据与程序版本不变时可从最近完成的图像继续。记录按图像写入，不能将不同权重、不同输入和不同代码路径的记录拼接。模型的低精度运算及优化器可能在其他设备和版本下产生数值差异。

## 核心实现

- detail_head.py 在语言模型裁剪前读取问题行查询和已有的图像键，沿用原始旋转位置编码。每个头只在 576 个图像位置内做 softmax，随后对问题词取均值和最大值。将每个数加 0.1/576 后取对数，按非填充面积加权标准化，标准差下限 0.1，截断到正负 4。
- fit_detail.py 令每格分数等于 256 维特征与共享权重的内积。格子可见面积比例乘以分数的指数，再归一化，得到定位概率。目标是标注框落在各格内的面积比例。总损失是空间交叉熵，加 0.5 倍的 softplus(1 − 自身框平均分 + 另一问框平均分)，再加 0.025 倍的权重平方和。以零初始化，在 CPU 上用 L-BFGS 拟合，上限 60 次迭代。
- detail.py 先算同一题原组合方案。用定位概率和邻域均值各占一半的分数，选择预留格。预留名额包含本来就会留下的格子。全部有效格先于纯填充格，随后按预留资格、原组合是否保留、原问题对比分和格子编号排序。对新选区重新计算融合，参数与原方法相同。
- detail_study.py 的 infer 只接收图片、两道问题文字、权重、配置和预算。第二问的预测区域仅用于另一问对照。grade 在两题完成后计算答案和覆盖率。开发集沿用原整数预算，并检查 CPU 计算能否复现。新留出集只用当前问题的 CPU 累积质量预算。
- 每种方法的 coverage 是每题 0 至 1 的覆盖比例，summary 中统一换算成百分数。missed 表示面积覆盖率为零的题数。other 条件的预留来自同图另一问，原始组合分数和总预算仍来自当前问题。drop 只去掉融合，保留位置与 guard 完全相同。

## 查看结果

已有完整数据和归档后，运行以下命令生成离线页。网页含有原始问题、参考答案和本机缩略图，仅供本地检查，不要提交到版本库。

~~~powershell
python -m vlm_lab.detail_report --out runs/detail-review.html
python -m vlm_lab.export_demo --with-detail
~~~

第一条命令生成单独页面。第二条需要已有的图像和视频数据，在 runs/showcase 下生成总览和三个离线回放。

打开 runs/detail-review.html，选择数据集和左侧对照，点击“改对”“改错”“保护后漏选”逐题排查。“放大目标”仅放大同一图像中的对应区域。预留格包含已经在原选区中的位置，不能将蓝色标记的数量直接理解为换入格数。

在[实验 09 的可选浏览器环境](09-studio.md)下，可以用以下命令核验离线和在线两种展示。

~~~powershell
node tests/detail_browser.cjs runs/detail-review.html
python tests/run_browser.py
~~~

实时工作台的图片菜单可选“小目标保护”及“画面优先”。实时提问的总预算按设备上的累计质量确定，答复上限 12 个新标记，研究实验用 CPU 整数预算和 6 个新标记。累计值落在边界附近时可能产生一格差异。实验报告以冻结记录为准。
