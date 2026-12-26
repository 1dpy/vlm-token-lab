# 实验 13　视频重放的复核与复测

## 只核对归档

在仓库根目录使用已有的 Python 环境。以下命令不加载模型或原始视频。报告可直接离线打开。

~~~powershell
python -m vlm_lab.replay_results dev
python -m vlm_lab.replay_results fresh
python -m vlm_lab.replay_results revisit
python -m vlm_lab.replay_report
python -m pytest tests/test_replay.py
~~~

每次校验都会读取实验 12 的逐题记录，检查原程序与本轮计算代码的指纹、样本次序、真实序列长度、回退原因和输出。另核对 300 次计时的输入、顺序、答案、选项分数、标记数量和各段之和。像素、特征、注意力图的逐元素核对在 GPU 上完成，归档保留判定结果。若要重做这些比较，使用下节命令。想对照本地题目与视频摘要，可在各阶段检查时添加 `--local`。

计时原始记录在 [latency.csv](../examples/replay/fresh/latency.csv)。trial 从 0 开始，method 指配置，k 为进入作答模型的视觉标记数。ms 为总耗时，prepare 包括提示构造、预处理、编码及所需的探测和选区，mix 是特征融合阶段，answer 包括构造最终输入和作答。时间单位为毫秒。resident 为本次计时前 PyTorch 已分配显存，mib 为该次峰值，两者单位为 MiB。pred 为模型选出的字母。

## 在核验过的配置上复测

先完成[视频数据与模型准备](12-replicate.md)。本轮核验环境为 RTX 4060 Laptop GPU、PyTorch 2.8.0+cu128、Transformers 4.56.2 及本仓库指定的 FP16 视频权重。单进程、单请求运行。保持供电和显卡负载稳定。复测会读取本地权重和视频，并在 runs 下保存逐源检查结果。

~~~powershell
python -m vlm_lab.replay_shapes
python -m vlm_lab.replay_study dev
python -m vlm_lab.replay_study fresh
python -m vlm_lab.replay_study revisit
~~~

形状扫描生成 runs/replay-probe/shapes.json。先与 [shapes.json](../examples/replay/shapes.json) 对照。两个种子下分界不同，或设备、版本变化时，应重新建立长度检查和等值实验。扫描时使用真实前缀及随机后缀，运行时只在右侧补零。正式评估仍以逐题前向比较为准。

默认按源断点续跑。重新测量请指定全新的路径，例如 `python -m vlm_lab.replay_study fresh --out runs/retest/fresh`。使用以下命令独立验证新目录，原归档保留不动。

~~~powershell
python -c "from pathlib import Path; from vlm_lab.replay_results import load,audit,summarize; m,d,t=load(Path('runs/retest/fresh')); audit(m,d,t,True); print(summarize(d,t))"
~~~

发布新结果时才使用 `python -m vlm_lab.replay_results fresh --pack`。该命令校验 runs/replay/fresh 后更新 examples/replay/fresh，其他两组同理。代码或旧实验归档发生改变会导致指纹检查失败。

## 实时演示与浏览器检查

启动 [实时推理](09-studio.md)，选择视频示例和带选项的问题，选择“跨帧投影”。取消特征复用，先用默认配置提问，再打开“视频选择题使用 CUDA 图重放”连续运行两次。第一次包含模型核验与建图，后续只在出现新长度组时建立新图。结果区列出建图时间与回退情况。关掉重放后使用原流程，点击“清空并释放显存”可释放已建的图。图像和自由短答沿用原流程。

网页展示两组答案，两组共享本次视觉编码。网页总等待还包含文件、预览和接口流程，不能直接和单分支计时表比较。可下载 JSON 比较同题同方法的 scores、kept、links、swaps 及 temporal_scales。

安装 Node 版 Playwright 并使用本机 Edge 后，可运行以下检查。第二项还会加载图像与视频模型。

~~~powershell
node tests/replay_browser.cjs runs/replay-report.html
python tests/run_browser.py
~~~
