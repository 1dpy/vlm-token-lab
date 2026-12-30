# R31 复算与现场演示

[预设条件](31-protocol.md) · [结果](31-results.md) · [环境](replicate.md)

进入项目根目录。下列复算读取数值和摘要，无需显卡、视频或模型。浏览器测试需 Edge、Node 和 Playwright。

~~~powershell
python -m vlm_lab.r31_results
python -m vlm_lab.r31_report
python -m pytest -q
python -m vlm_lab.verify_all
node tests/r31_report.cjs
~~~

打开 runs/31 水平位移三元组.html。选择人或物品，再依次查看全量、区域复用、仅保留区和方向融合。筛选三段同答的错误，检查每段的位移和预测。原始数值在 examples/balance。三类标签 0、1、2 分别表示左、右、水平位置基本不变。每行记录同源三段的分数。先按每轮选项位置还原内容，再与标签比较。轮换不作为额外独立样本。

## 原始推理与重训

在一个单独副本中使用项目原环境、视频模型、R29 评分头、Perception Test 官方原始标注和历史核验缓存。R30 的来源清单及三份指纹文件 runs/r30/historical.json、dev_local.json、confirm_local.json 见 [R30 复现](30-replay.md)，无需重跑旧模型。需要官方数据访问权限、约 2.3 GB 新视频及额外的帧与特征缓存。原始测试使用 RTX 4060 Laptop GPU，PyTorch 2.8.0+cu128，Transformers 4.56.2。不同硬件的数值与速度可能不同。

~~~powershell
python -m vlm_lab.r31_data
python -m vlm_lab.r31_data --fetch
python -m vlm_lab.r31_audit dev
python -m vlm_lab.r31_full
python -m vlm_lab.r31_audit fit
python -m vlm_lab.r31_cache
python -m vlm_lab.r31_fit
python -m vlm_lab.r31_study dev
~~~

r31_data 仅从官方训练与验证分区提取指定来源，检查媒体 CRC。r31_audit 逐来源比对历史和组间指纹。所有分区按整段原视频划分。独立确认必须通过开发门槛。若训练、程序或输入发生变化，请另建运行目录。以下 --build 会写该副本中的归档，避免覆盖原始结果。

~~~powershell
python -m vlm_lab.r31_audit confirm
python -m vlm_lab.r31_study confirm
python -m vlm_lab.r31_results --build
python -m vlm_lab.r31_report --local
node tests/r31_report.cjs --local
~~~

--local 生成 runs/31 本机三段画面.html，仅供原始数据的授权用户核查。勿将源视频、帧或模型参数上传至公开仓库。

## 实验台

运行 python -m vlm_lab.studio --open。在压缩实验中选择视频、水平位移判断，再点击填入示例问题。使用镜头不动、单人横向运动的短视频。系统均匀取八帧，标准化时间提示。倒放配对可复核方向，实际演示无需参考答案。只有在片段确实存在横向位移时，倒放预期才应改变选项。

~~~text
Where has the person moved horizontally from start to finish?
A. To the left
B. To the right
C. Almost unchanged
~~~

这是专用三选一模式。题干通过英文关键词选择人物或物品参数，选项需能分别对应左、右、基本不变。演示读取本地 runs/r31/motion.npz 并校验数组摘要。部署模式不依赖训练视频。自由对话沿用原有路径。
