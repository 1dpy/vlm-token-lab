# 图像与视频实验索引

本仓库将压缩算法、实测结果和演示程序分开。初次阅读可以从下表选择一个问题，先读结果，再对照协议和具体实现。

| 问题 | 结果与数据 | 关键实现 | 复现 |
| --- | --- | --- | --- |
| 只编码四帧，能否用更少的时间保留八个时间点？ | [四帧编码实测](23-results.md) | [选帧与逐格补全](../vlm_lab/bridge.py) | [对照设计](23-protocol.md) |
| 换一批图像、视频和保留比例，结论还成立吗？ | [R22 独立复验](22-audit.md) | [图像](../vlm_lab/sealed.py)、[视频](../vlm_lab/sealed_video.py) | [复算](../vlm_lab/sealed_results.py) |
| 如何核对多个人物的候选顺序和运动方向？ | [动作与方向](21-results.md) | [人物排序](../vlm_lab/action_rank.py)、[轨迹](../vlm_lab/tracking.py) | [复核](21-results.md#复现) |
| 谁在做这个动作？中文提问能看懂前后变化吗？ | [人物定位与视频问答](20-results.md) | [人体姿态](../vlm_lab/person.py)、[按题型对照](../vlm_lab/story.py) | [逐组复算](20-results.md#复现) |
| 局部放大后如何选框？动作发生在什么时候？ | [追加复测与消融](19-results.md) | [局部检测](../vlm_lab/zoom.py)、[时间参照](../vlm_lab/timeline.py)、[联合判时](../vlm_lab/time_vote.py) | [复算与重新推理](19-results.md#复现) |
| 怎样按问题找动作，区分多个同类物体？ | [逐组对照](18-results.md) · [视频](../examples/moments/summary.json) · [定位](../examples/instances/hold-summary.json) | [问题选帧](../vlm_lab/question_frames.py)、[候选排序](../vlm_lab/instances.py) | [评测规则](18-protocol.md) |
| 自适应取帧有多大收益？物体框能否更准？ | [扩大复测](17-results.md) · [数值汇总](../examples/chat/study-summary.json) | [选帧](../vlm_lab/keyframes.py)、[定位](../vlm_lab/grounding.py) | [评测规则](17-protocol.md) |
| 能用中文自由提问和追问吗？ | [自由对话](15-chat.md) | [上下文](../vlm_lab/chat_io.py)、[千问与可选压缩](../vlm_lab/qwen_chat.py) | [原生生成核对](../tests/check_qwen.py) |
| 延后压缩能否补回错题？单次探测能比全量快吗？ | [14](14-replicate.md) · [汇总](../examples/refine/summary.json) | [延后融合](../vlm_lab/delayed.py)、[时空邻接表](../vlm_lab/local_probe.py) | [复现步骤](14-replicate.md) |
| 同一张图换一个问题，选区和回答会变吗？ | [05](05-results.md) · [逐题记录](../examples/gqa/scores.csv) | [策略](../vlm_lab/policy.py)、[缓存](../vlm_lab/llava.py) | [图像基础](replicate.md) |
| 视频倒放后，模型能同时答对两边吗？ | [07](07-video-results.md) · [记录](../examples/video-test/scores.csv) | [响应差和配对](../vlm_lab/evidence.py)、[正反探测](../vlm_lab/video_study.py) | [视频对照](07-replicate.md) |
| 预留位置能否减少小目标漏选？ | [10](10-results.md) · [记录](../examples/detail/hold/scores.csv) | [浅层定位](../vlm_lab/detail_head.py) | [小目标](10-replicate.md) |
| 扩大融合后，怎样补偿注意力？ | [11](11-results.md) · [记录](../examples/fusion/hold/scores.csv) | [补偿实现](../vlm_lab/fusion.py) | [固定选区](11-replicate.md) |
| 去掉与时间变化平行的融合分量有帮助吗？ | [12](12-results.md) · [记录](../examples/temporal/fresh/scores.csv) | [残差投影](../vlm_lab/temporal.py)、[末层复查](../vlm_lab/temporal_precision.py) | [跨帧对照](12-replicate.md) |
| 压缩后实际等待多久？ | [13](13-results.md) · [原始计时](../examples/replay/fresh/latency.csv) | [图重放](../vlm_lab/replay_runner.py)、[计时](../vlm_lab/replay_study.py) | [速度对照](13-replicate.md) |

## 分清三种运行方式

1. 只核对已有数值。在仓库根目录运行 `python -m vlm_lab.verify_all`。对 05、07、10 在临时目录重新汇总并核对，对 11、12、13 调用各自的归档审计入口。不会加载权重。用 `python -m pytest -q` 运行单元与归档测试。
2. 对已有材料做离线回放。速度报告可以从仓库直接生成。其他页面需要本机原始媒体，准备好后按 [README](../README.md) 的导出命令生成。离线回放使用已记录的预测。
3. 在新素材上真实推理。按[实时系统说明](09-studio.md)准备模型，运行 `python -m vlm_lab.studio --open`。重放选项只对已验证的设备、软件与视频选择题启用。页面的等待时间包括两组推理，请勿作为单组性能数据。

## 对照时保持什么不变

- 05 的固定、交换和自适应策略面向同一批题，完整模型是总体基线。图像 2353078 可用来检查融合引入的错误。
- 10 与 11 各自使用独立留出图像。前者比较对象覆盖与短答，后者使用同一选区比较首步全词表分布。小目标定位需要单独拟合，成对保留与选择性融合无需训练。
- 07 的双向探测仅读取当前视频。正放和倒放文件给出两条独立输入，配对仅发生在评测阶段。
- 12 的候选字母分布和 11 的全词表分布有不同支持集。13 沿用先前视频，目标是输出一致与耗时复测，不能把这些题再次计为新增样本。
- 程序可从保存的数值重算汇总。重新判分需本地原始数据。复验特征、注意力图和末层输出则需加载模型重新计算。
