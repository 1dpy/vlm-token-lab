# 真实图像实验复现指南

## 只复查数值

Python 3.12 环境安装 NumPy 后执行下列命令。用同一算法重新计算七组结果、六组配对对照、分位区间和独立复测。输入不含原始图片和问题，判分依赖记录中的逐题布尔值。需要校验判分时请准备下文的数据并加 --verify-labels。

~~~powershell
python -m vlm_lab.results examples/gqa runs/verification
git diff --no-index examples/gqa/summary.json runs/verification/summary.json
~~~

## 准备模型与数据

实验机为 Windows、Python 3.12、RTX 4060 Laptop 8 GB。在仓库根目录执行。建议预留 25 GB 以上的可用磁盘空间，下载量主要来自约 14.1 GB 的权重。使用前请核对 [LLaVA 模型说明](https://huggingface.co/llava-hf/llava-1.5-7b-hf)及 [Stanford GQA 说明](https://cs.stanford.edu/people/dorarad/gqa/download.html)。仓库仅提供下载和评测代码。下载端点需要支持 HTTP Range。

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements-real.txt
& $py -m vlm_lab.get_llava
& $py -m vlm_lab.gqa
& $py -m pytest -q tests/test_real.py tests/test_image_transfer.py
~~~

模型文件从 ModelScope 上 llava-hf/llava-1.5-7b-hf 仓库获取，下载后比对 vlm_lab/llava_files.json 中的 SHA-256。若上游更新导致清单不匹配，先核对版本。程序不执行远程仓库的 Python 代码。固定使用 Transformers 4.56.2 的语言层与动态缓存接口。

数据文件夹 data/gqa 存放平衡验证问题、验证场景图、152 张 JPEG 和 pairs.json。网络中断后重跑同一命令，已有图片按 ZIP 内的 CRC 校验。相同数据、Python 版本和种子下应有 7244 张符合配对条件的图像。问题文件 SHA-256 为 2f675643c0cfffe0485dbae0c0c0dfc16b547443309a98544502bc1ae87c0779，场景图为 3224baf1e87e56d0faa52a9d62bbd5cd79a6528e15957d0bd886de7f0d6c9a41。按 design.json 中的图像 ID、题号与各图 SHA-256 核对样本。论文中“测试集”均指官方验证集的研究子样本。

## 生成与复测

~~~powershell
& $py -m vlm_lab.benchmark --out runs/gqa
& $py -m vlm_lab.results runs/gqa runs/final --verify-labels
& $py -m vlm_lab.diagnostics runs/final
~~~

第一步逐题执行 7 个条件，另对前 8 题的 6 个可独立执行方法各复测 3 轮。保持接电，固定性能模式，尽量减少其他 GPU 工作。不同时启动演示推理。每完成一张图就保存一个 pair 文件，重新执行可续跑。改动代码或配置后使用新目录，避免混用不同版本的记录。对照实验开始前会比较 8 道开发题的原生生成和分层前向，发现标记序列不同会中止，检查模型版本与设备环境后定位差异。

- design.json 记录版本、图像与题号清单、开发集阈值、无标签预算预扫描和原生输出校验。
- records.json 中 rows 对应一张图的两问。results 的键为 full、uniform、zip、fixed、swap、adaptive、fusion。prediction 是解码短答，ids 是生成标记，correct 是按协议判分的布尔值。
- kept 使用原始 24 × 24 网格从零开始的行优先编号。full 省略索引。zip 的索引包含主图块和锚点，另计 1 个 CLS。fused 表示实际参与局部融合的未入选位置数。
- ttft 与 elapsed 以毫秒记录首标记和整段生成的时延，mib 是峰值已分配显存。elapsed 包含生成循环中读取词编号的同步，排除最终字符串解码。交换组依赖另一题，耗时只作排障使用。
- timing.json 保存重复测量，scores.csv 便于逐题查看，summary.json 给出按图像重采样的配对结果。coverage.csv 记录对象框面积覆盖率，diagnostics.json 给出覆盖率差及按运行次序分四段的时延。
- 计时没有扣除预处理或策略开销。设备温度、操作系统调度及背景负载都会影响观察值。不同精度、硬件与内核版本也可能改变少量生成结果。

## 回放与本地服务

准备好 GQA 后可直接使用已归档记录生成离线版。所有图像缩略图与题干仅在本机组装，生成的 HTML 留在 runs 中。如需查看自己复现的数据，将 examples/gqa 换为 runs/final。

~~~powershell
& $py -m vlm_lab.demo --records examples/gqa --output runs/demo.html
& $py -m vlm_lab.demo --records examples/gqa --port 8765
~~~

第二条命令开启 http://127.0.0.1:8765/ 。勾选遮罩、网格或对象框，切换问题和策略。上传新图片需要本地模型和 CUDA，首次提交会加载权重。仅接受 8 MB 以内、1600 万像素以内的 JPEG、PNG、WebP 和短英文问题。阈值只对两种自适应策略生效。服务串行处理请求，不写入上传文件。按 Ctrl+C 退出并释放模型。

## 合并导出图像和视频演示

先按上文准备 GQA，再按[视频复现说明](07-replicate.md)安装依赖并准备视频。使用仓库中的实验归档和本地素材导出，不会重新推理。图像页展示实验 05 的七组条件，视频页展示实验 07 的十组条件。实验 08 的 24 张开发图另列在总览中。

~~~powershell
& $py -m vlm_lab.export_demo
~~~

打开 runs/showcase/00 实验总览.html。三份 HTML 可一起移动，保持同一目录和原文件名即可。回放包含本地媒体和题干，默认输出目录已从 Git 排除。演示时可以断开网络，已有样本回放不需要 GPU。

## 验证图像上的成对保留

实验 08 使用 05 的开发图编号和已校准预算，在相同位置分别运行删除和选择性融合。默认使用 examples/gqa/design.json。复现者也可将 --design 指向自己生成的 runs/final/design.json。

~~~powershell
& $py -m vlm_lab.image_transfer --out runs/image-transfer
& $py -m vlm_lab.image_transfer --verify runs/image-transfer
& $py -m vlm_lab.transfer_geometry runs/image-transfer
~~~

通用提示按图计算一次。该实验不单列首标记时延，不能用实验 05 的时延代替。records.json 保存按原图配对的每题答案、保留格、配对和融合关系。summary.json 保存同一开发集内的改对改错数。
