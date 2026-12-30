# R28 复核与复现

[开发约定](28-development.md) · [确认方案](28-protocol.md) · [对照结果](28-results.md)

## 在源码副本复算

从仓库根目录运行，环境见 [依赖说明](replicate.md)。数值复算只用本项目的 Python 环境，不需要 GPU、模型或原媒体。浏览器测试另外需要 Node、Playwright 和 Edge。

~~~powershell
python -m vlm_lab.r28_results
python -m vlm_lab.r28_report
python -m pytest -q
python -m vlm_lab.verify_all
node tests/r28_report.cjs
~~~

打开 runs/28 问题感知证据保留.html。选择原删除、原选区复用或者同片换题作为参照。末列挽回题数始终以全量正确且原删除答错的题为分母。位置图按帧从左到右排列，逐格呈现原选区和新选区的交集与差集。

examples/retention 下的 development.jsonl 与 examples/adaptive/videos.jsonl 按源摘要和题号对应，供复算开发选择。video.jsonl 和 objects.jsonl 保存选区序号、各方法的三项分数、参考选项编号和来源摘要。plan.json 固定方法、输入与环境。times.json 是 20 段视频各 3 轮 5 种方法的实测时间。summary.json 汇总配对变化。原始视频与问题、权重、个人文稿不随代码分发。

## 在另一份目录重跑推理

保留 examples 中的历史数值。选用 RTX 4060 Laptop GPU、PyTorch 2.8.0+cu128、Transformers 4.56.2。计算图实现沿用 replay_runner 对硬件与版本的限制。下列命令会下载原数据并重建本轮记录，应使用新副本。无需训练，也不需要 R27 的融合系数。

~~~powershell
python -m vlm_lab.get_video
python -m vlm_lab.r27_data video
python -m vlm_lab.r28_data
python -m vlm_lab.r28_transfer
python -m vlm_lab.r28_dev
python -m vlm_lab.r28_choice
python -m vlm_lab.r28_study --freeze
python -m vlm_lab.r28_study
python -m vlm_lab.r28_results --build
python -m vlm_lab.r28_report
~~~

开发检查会对比原 470 题保留序号，确认所用的原删除路径没有变化。冻结前重建编号选择，检查原始视频摘要与八帧缓存。正式计分核对冻结摘要，并在两组的第 1、49、97、145 段首题检查无压缩续算与完整模型、压缩续算的普通执行与计算图执行是否一致。计时逐次核对分数。若不同设备或版本改变了结果，应另存为新的复现记录。程序会复用已写出的逐段结果，不要把不同版本的缓存混在一起。

可选的相近画面排查需要原有的 runs/changes/new 和 data/r27/video。前者来自 R26 的 change_data 和 change_frames。运行 python -m vlm_lab.r28_audit，读取 runs/r28/screen.json。每帧缩成 9×8 灰度图，横向相邻亮度比较得到 64 位，八帧拼成 512 位。统计汉明距离不超过 25 位的候选对，只提示检查，不改变样本。该检查只覆盖指定缓存与对应时间顺序，无法检出所有裁剪、错时片段、同场景或预训练重叠。
