# 复现视频留出实验

[实验方案](07-video-protocol.md) 和推理代码先于留出集实验提交在 cf75c73。[实验报告](07-video-results.md) 单独列出原始答案、差分诊断和性能。请在仓库根目录运行。使用 Python 3.12。模型、视频和网页均保存在本机。

## 复算归档数据

安装 [GPU 环境及基础依赖](replicate.md) 和 requirements-media.txt。已有环境直接使用对应的 Python 路径。复算统计无需下载模型或视频，也不执行推理。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-media.txt
& $py -m vlm_lab.video_results examples/video-test runs/check-video
git diff --no-index examples/video-test/summary.json runs/check-video/summary.json
& $py -m pytest -q
~~~

两份汇总相同，git diff 无输出。每个归档包含以下文件。

- design.json 记录开发集编号、当前集合的源视频顺序、常量、推理脚本及资产清单的 SHA-256、模型运行环境。
- records.json.gz 是压缩后的 UTF-8 JSON，按源视频组织。每个源有两条记录，依次对应官方原版和倒放版。含抽帧时间、四条注意力向量、十个条件的原始分数、同内容逆序分数、预测、判分、保留位置、配对替换和融合去向。未压缩组用空列表表示全部 512 格。
- scores.csv 每行是一个视频版本在一个条件下的预测。reversed 为 1 表示官方倒放版。delta_prediction 是同一版本内的差分诊断。两个方向的官方文件各自独立推理。
- summary.json 保存题型统计和成对差异。timing.json 是独立计时的原始值。geometry.json 保存后续几何审计所需的画面尺寸和各组填边统计。完整核对本地标注需加 --verify-labels。

## 准备数据和交互回放

~~~powershell
& $py -m vlm_lab.get_video
& $py -m vlm_lab.video_results examples/video-test runs/audit --verify-labels
& $py -m vlm_lab.video_report --records examples/video-test --recheck examples/video-recheck --output runs/video-report.html
~~~

直接打开 runs/video-report.html。模型的原始作答和额外的倒序诊断分开展示。缩略图缓存在 runs/filmstrip-v1 中。更换数据版本或修改缩略图代码时，用 --cache 指向新目录。页面包括本地素材和题干，请仅在获许可的范围内使用。

## 从头运行推理

~~~powershell
& $py -m vlm_lab.order_probe
& $py -m vlm_lab.video_study --split dev
& $py -m vlm_lab.video_results runs/video-dev runs/rebuilt-dev --verify-labels
& $py -m vlm_lab.video_study --split test
& $py -m vlm_lab.video_results runs/video-test runs/rebuilt-test --verify-labels
& $py -m vlm_lab.video_geometry runs/rebuilt-test
& $py -m vlm_lab.video_report --records runs/rebuilt-test --output runs/rebuilt.html
& $py -m vlm_lab.video_recheck --archive runs/rebuilt-test --out runs/repeat-video
~~~

比较时检查样本顺序、每题预算、答案、选区、融合去向及代码摘要。每个源完成后写入一个断点文件。中断后对同一输出目录重跑相同命令即可续跑。配置变化时使用 --out 指定新目录。计时会受设备状态和后台负载影响，复现时尽量保持同一电源模式和空闲显卡。最后一条命令用原顺序复测并计算额外的配对置换检验，要求代码、硬件、运行环境与该次主实验一致。需要在页面显示复测结果时，重跑 video_report 并加 --recheck runs/repeat-video。

## 字段与坐标

- 每格的编号为 64 × 帧号 + 8 × 行号 + 列号，程序内各编号从 0 开始，回放页显示的帧号与格号从 1 开始。八帧独立保留图块，每帧内按行优先排序。
- swaps 的三个字段依次是锚点、换入格、换出格。links 依次是被融合的格、接收格、余弦相似度。接收格的所有来源合计只占 25%。
- attention 按正向问题、正向通用提示、反向问题、反向通用提示存储。后两条的帧块要倒序才能对齐原视频。正反向的时间槽始终递增。
- logits 和 back 分别是正序与逆序阅读同一批特征时各字母的首标记分数。两者之差去除选项均值后，与未压缩模型做逐题均方差，再跨题取均值和平方根。该数值表示与完整模型的接近程度，正确性以数据集标注为准。
