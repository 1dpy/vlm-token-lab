# R32　从逐题分数复核融合

[预设条件](32-protocol.md) · [评测结果](32-results.md) · [环境](replicate.md)

## 只复算数字

进入源码根目录，使用项目环境。前五条只读脱敏记录或生成离线页面，无需模型或原始图片视频。浏览器检查使用 Node、Playwright 和 Edge。

~~~powershell
python -m vlm_lab.r32_results
python -m vlm_lab.r32_contrasts
python -m vlm_lab.r32_attribution
python -m vlm_lab.r32_report
python -m vlm_lab.verify_all
python -m pytest -q
node tests/r32_report.cjs
~~~

打开 runs/32 删区信息对照.html，先选“仅保留区”，再切到“再加删区统计”。前者检查两种删区信息的合计作用，后者单独检查内容残差。在“拟合和开发未见”中查看改对和误改。未见指规范化后完整题干不同，不排除相同句型。

examples/content 下，两个 training 文件记录来源摘要、每档开发损失、开发分数与所选权重摘要。plan 文件固定脚本、环境、来源顺序和近重复筛查。image.jsonl 和 video.jsonl 每行一个来源，items 中 y 从 0 起算，z 为各方法按原选项位置排列的分数，n 和 index 为保留数与位置摘要。取首个最大值作为答案。times 文件包含每轮毫秒数，summary 为汇总。group 依次以 0 到 7 表示属性、关系、物体、全局、物理、语义、抽象和记忆。

## 复跑原始推理

需要原实验的本地数据及权限。原配置为 RTX 4060 Laptop GPU、PyTorch 2.8.0+cu128、Transformers 4.56.2、SmolVLM2-256M。数值复算与原始推理的依赖不同。复跑不需要其他问答模型或 R31 方向参数。仅补充归因用到 runs/r29/private.npz，可按 R29 复现步骤获得。

- 准备原项目的 GQA 题库和历史清单、旧图像缓存、data/r27/image、Perception Test 元数据、R29 的拟合和开发视频及其八帧缓存。准备 runs/r30 和 runs/r31 历史指纹及之前各轮的去重记录。具体由 r32_data.py 的 images、videos 和 r30_data.history 读取。历史缓存准备见 [R29](29-replay.md)、[R30](30-replay.md)、[R31](31-replay.md)。
- 在独立工作副本中运行。原记录作为只读基准留在原目录。若要另测计时，先把副本中的 examples/content 整体移至副本外保留，再建空目录。脚本遇到已有冻结结果会检查一致性并跳过已完成计时。不同显卡、驱动、视频解码或依赖版本可能使结果不同。

~~~powershell
python -m vlm_lab.r32_data image
python -m vlm_lab.r32_data video
python -m vlm_lab.r32_cache video both
python -m vlm_lab.r32_cache image both
python -m vlm_lab.r32_study video fit
python -m vlm_lab.r32_study image fit
python -m vlm_lab.r32_study image plan
python -m vlm_lab.r32_study video plan
python -m vlm_lab.r32_study video confirm
python -m vlm_lab.r32_study image confirm
python -m vlm_lab.r32_results --build
python -m vlm_lab.r32_contrasts --build
python -m vlm_lab.r32_attribution --build
python -m vlm_lab.r32_report --local
node tests/r32_report.cjs --local
~~~

补充归因在查看结果后提出，不参与采用判定。diagnostic 记录冻结的旧上下文与旧保留区统计读出分数，attribution 是新保留区读出与两者及统计组的配对比较。polarity 记录每道是非题的肯定项位置及各模型的回答分布。最后两条只适用于有媒体权限的本机。生成页面包含缩略图、原题和选项，留在 runs 内，不随源码发布。每类任务只对前 24 个来源的第一题单独计时。不要将本次确认样本再用作改动后的独立验证。
