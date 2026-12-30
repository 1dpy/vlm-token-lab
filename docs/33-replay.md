# R33　同题换图复核

[冻结协议](33-protocol.md) · [开发纠错](33-mask.md) · [结果](33-results.md) · [环境](replicate.md)

## 从逐题分数复算

在源码根目录使用项目 Python 环境。数值复算不需要原图、显卡或权重。浏览器检查使用安装了 Playwright 的 Node 和 Edge。

~~~powershell
python -m vlm_lab.r33_results
python -m vlm_lab.r33_recovery
python -m vlm_lab.r33_report
python -m vlm_lab.verify_all
python -m pytest -q
node tests/r33_report.cjs
~~~

用浏览器打开 runs/33 同题换图.html。按任务切换方法，查看两图都对、两图都错和两图答案相同的配对。实验台也可进入同题换图报告。带原图的版本只在本地生成。

examples/selective 内的 inputs 使用题干、来源、题号和文件摘要。group 为 0、1、2 时依次表示属性、物体、关系。每对两个来源各自独立推理，y 为 0 表示否，1 表示是。smol、qwen 和 compressed 记录两种答案的首步对数分数，顺序为否、是。按第一个最大值判定。每个题干只计算一次灰图分数，两侧共享。idx 是按原图行序排列的保留格编号。counts 依次记录参与融合的删区格数和实际收到信息的保留格数。times 按图、方法和轮次记录毫秒。

base、plan 固定程序、权重、环境与输入摘要。gate 只由开发组产生。mask_audit、order_audit 保存纠错前的开发记录，video_audit 只用于更正 R29 开发诊断。按配对有放回重抽 10000 次，准确率、相对耗时、旧视频诊断分别使用随机种子 3301、3302、3303。计时先按图取三轮中位数，相对开销按图求比后再取中位数，区间按 12 对重抽。两列耗时中位数直接相除会得到不同的量。

## 重做原始推理

原机使用 RTX 4060 Laptop GPU、PyTorch 2.8.0+cu128、Transformers 4.56.2、Qwen2.5-VL-3B-Instruct 四比特 NF4 和 SmolVLM2-256M。权重文件由 get_qwen 和 get_video 所列清单核对。原始推理需要自行取得相应数据和模型的使用权限。

1. 在独立工作副本中保留原项目的 GQA val_balanced_questions.json、历史图片和查询清单、data/r27/image、data/r32/image.json 和对应图片。清单解析见 r33_data.history 与 sealed.prior。补做视频诊断需要原 [R29 开发组](29-replay.md) 视频与八帧缓存。历史准备见 [R32](32-replay.md)。
2. 在副本外保存发布版的 examples/selective，使用空的 examples/selective 和 runs/r33。不要覆盖原实验。已有冻结文件会被复用或触发一致性检查。r33_data 从 GQA 原始压缩包按字节范围读取缺失图像，检查 CRC 和文件长度，需要支持分段请求的网络。两组的来源和规范化题干应与发布记录一致。
3. 顺序运行下列命令。开发门槛未通过时停止压缩。保留失败记录，检查环境、权重和原生接口输出。

~~~powershell
python -m vlm_lab.r33_data
python -m vlm_lab.r33_base dev
python -m vlm_lab.r33_video_audit
python -m vlm_lab.r33_study dev
python -m vlm_lab.r33_base confirm
python -m vlm_lab.r33_study confirm
~~~

把存档的 mask_audit.json 复制回副本 examples/selective，供复算器核对最初的异常记录。新运行从一开始就对均匀网格排序，无需迁移旧开发输出。仅在具备本地原图时使用最后两条命令。

~~~powershell
python -m vlm_lab.r33_results --build
python -m vlm_lab.r33_recovery --build
python -m vlm_lab.r33_report --local
node tests/r33_report.cjs --local
~~~

有数据权限和两套本地模型时，另开终端运行 `python -m vlm_lab.studio --port 8771`。在实验台点击“同题换图”，上传静态图片并输入英文是非题。复核实时结果可用 `node tests/r33_live.cjs http://127.0.0.1:8771/`。该检查取确认组首张图，对照单路径与三路比较的原始分数、保留位置和融合计数，不写回评测记录。

recovery.json 是补充分析。按全量和问题删除答对与否分为四组，各组列出题数和三个方法答对的题数。用它区分被挽回的答案和新引入的错误，不参与采用判定。

新的计时会随系统负载和设备而变。公开源码可复核数值和程序摘要，无法单独还原原图、问题及历史去重库。更改方法后应另留确认样本。
