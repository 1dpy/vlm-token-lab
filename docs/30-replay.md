# R30 复核与演示

[配对规则](30-protocol.md) · [配对结果](30-results.md) · [上一轮模型配置](29-replay.md)

## 查看归档

从项目根目录使用 [项目环境](replicate.md)。数值复算不需要 GPU、模型或原视频。浏览器验证另需本地的 Node、Playwright 和 Edge。

~~~powershell
python -m vlm_lab.r30_results
python -m vlm_lab.r30_probe
python -m vlm_lab.r30_report
python -m pytest -q
python -m vlm_lab.verify_all
node tests/r30_report.cjs
~~~

打开 runs/30 视觉反事实配对.html。主比较选择两类变换，自然视频和远离边界的子集分别统计。切换 R28 与 R29，可以按双对、只对一侧、答反或任意换答筛选。画面与题目正文不在仓库中。

examples/counterfactual 内 dev_inputs 与 confirm_inputs 是来源、画面和问题摘要、选项编号、归一化横坐标与近似副本核查结果。prompt 字段只存散列。两份 plan 固定代码、环境与输入。dev 和 confirm 的 JSONL 记录逐对原始分数、两种轮换的独立分数、灰图结果和位置摘要。每对灰图输入、顺序和时间提示相同，只运行一次，结果用于两侧。decision 记录唯一开发候选的去留，times 是单次时间，quality 是边界核查标记，summary 按确认前固定的程序汇总。diagnostic 是分数响应的补充描述，不用于选方法。

## 从原媒体复现

推荐新目录，不要混用不同程序生成的缓存。需要与 R29 一致的 RTX 4060 Laptop GPU、PyTorch 2.8.0+cu128、Transformers 4.56.2。按 R29 步骤准备视频基座、runs/r29 目录中的拟合参数与训练摘要。无需重新推理 R29 确认组，不使用千问模型。R30 需要约 4.81 GB 新原片，另需标注和八帧缓存。近似副本核查还需要本地留存的 R26 至 R29 帧缓存共 1,296 份。以下步骤取决于官方数据可用性和访问条件。

~~~powershell
python -m vlm_lab.r30_data
python -m vlm_lab.r30_data --fetch
python -m vlm_lab.r30_audit history
python -m vlm_lab.r30_audit dev
python -m vlm_lab.r30_study dev
python -m vlm_lab.r30_audit confirm
python -m vlm_lab.r30_study confirm
~~~

r30_data 从校验后的 Perception Test 验证标注重建清单，r30_audit 检查其摘要。开发与确认分开冻结，先存开发决定后才能执行确认。中断后可以续跑同一版本。确认结果不用于修改开发门槛。独立复现时，下列两项 --build 会写入该副本的数值目录，请另存原始数据。机器负载会影响时间。

~~~powershell
python -m vlm_lab.r30_results --build
python -m vlm_lab.r30_probe --build
python -m vlm_lab.r30_report --local
node tests/r30_report.cjs --local
~~~

--local 只供有权访问原始数据的研究者在本机检查。生成的 runs/30 本机画面与问题.html 嵌入了实际帧和原题，不要公开分发。

## 现场演示

运行 python -m vlm_lab.studio --open，进入压缩实验和视频，选择原删除、区域复用或 R29 重评分。三选一填入自己能判断的英文问题，选择水平镜像或倒放。例如用一段只有一个球从左移到右的视频。

~~~text
From the first frame to the last, which way does the ball move horizontally?
A. Left
B. Right
C. No net horizontal motion
~~~

演示对原视频均匀采样的八帧做变换，不读取研究标注。每侧独立编码，输入相同的相对时间提示。界面上方选区和耗时为原片，配对面板另列变化后答案。系统不知道用户视频的标准答案。选择倒放前要考虑问题的答案是否应当反转。变换不会自动改变场所、物体颜色等事实。导出 JSON 无图片，含本次提交号。中文自由问答和默认视频压缩不变。
