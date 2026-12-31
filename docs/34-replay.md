# R34　同等优化的计时复现

[预设条件](34-protocol.md) · [实验与误差](34-results.md) · [上轮图像对照](33-replay.md) · [项目环境](replicate.md)

## 复核归档数字

在项目根目录使用原 Python 环境。以下命令不需要原始图片、GPU 或模型权重。浏览器脚本使用安装了 Playwright 的 Node 与 Edge。

~~~powershell
python -m vlm_lab.r34_results
python -m vlm_lab.r34_stability
python -m vlm_lab.r34_report
python -m vlm_lab.verify_all
python -m pytest -q
node tests/r34_report.cjs
~~~

打开 runs/34 推理加速.html。图中每一行都是独立推理。先看优化全量和优化选择性融合，再比较各自优化前后。逐图表可查看原始三轮时间。

examples/latency 中的 profile 是 12 张开发图的原路径时间线。dev 为 32 对开发检查，inputs 为新组文件摘要与标签，plan 固定代码、输入和顺序。confirm 记录新组四种路径的输出，regression 存旧组的两种加速输出。原始参考读自 examples/selective。times 为 48 张图的各方法三轮毫秒数，resources 包括建图时间和显存，summary 是复算结果。

- full、short、fast_full、fast_short 分别表示原全量、原融合、优化全量、优化融合。plan.order 用这四者的下标 0 至 3 表示轮换顺序。每图连续三行。
- z 按否、是排列，分数相同时选否。idx 为压缩选区，counts 为参与融合的删区格数与接收格数。matched 要求预测类别及相应的 idx、counts 相同。exact 额外要求原始分数也相同。两个计数均先列全量再列融合。
- 为复用 R33 的配对统计函数，summary 的 scores 和 original 里以 drop 键存储压缩路径，本轮均为选择性融合。scores 代表优化版，original 代表原版。两者中的 drop-full 表示融合相对全量，原始记录里的 short 均可核对。
- 每图先取三次中位数。速度字段 delta 的 x-y 表示 100 × (1 − x 的时间 / y 的时间)，正值代表节时。统计以图为单位取中位数，按原题对应的两图成对重抽 10000 次，时间用种子 3401，正确率用 3301。P90 使用各图中位数的第 90 百分位数。

## 重新运行模型

需要可用的本地模型与数据权限。本机为 RTX 4060 Laptop、PyTorch 2.8.0+cu128、Transformers 4.56.2、bitsandbytes 0.48.2。沿用 R33 的四比特 Qwen2.5-VL-3B-Instruct、GQA 图片、题库与历史去重清单。由 get_qwen 的文件摘要核验模型。无需训练，也不用下载其他基座。使用独立副本，保留发布包里的 examples/selective 与原项目数据，另准备空的 examples/latency 和 runs/r34。不要覆盖原实验。

~~~powershell
python -m vlm_lab.r34_profile
python -m vlm_lab.r34_data
python -m vlm_lab.r34_dev
~~~

r34_data 核对历史 2232 张图片，并从 GQA 原始图片压缩包读取缺失文件，要求网络支持分段请求。索引和图片由 CRC、文件长度和摘要核验。开发阶段若答案或选区改变，或相对优化全量的逐图节时中位数不足 5%，停止启用。通过后执行以下命令。

~~~powershell
python -m vlm_lab.r34_study
python -m vlm_lab.r34_results --build
python -m vlm_lab.r34_stability --build
python -m vlm_lab.r34_report
~~~

耗时不要求在其他机器逐毫秒一致。r34_study 按输入组保存进度，重启时检查冻结标识。若中断，已有文件会保留，建图记录取完成时的进程。不同版本的算子可能改变浮点结果，因此保留原实现做逐图校验。新确认样本在这一轮后只用于回归。

## 本机试用

运行 `python -m vlm_lab.studio --open`，点击“推理加速”。输入英文是非题。首轮会建立计算图，切换到其他模型并卸载后需要重建。在验证配置外，沿用普通路径。优化路径若遇到过长输入，语言部分按原长度执行。选择对比时，分别计算优化融合和优化全量，直接删除仅展示原始回答。

有本机授权数据时可运行 `node tests/r34_live.cjs http://127.0.0.1:8772/`，将端口换成启动窗口显示的值。脚本检查切换图片、开关加速、返回原图再次推理时的输出，不写回实验记录。
