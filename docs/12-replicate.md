# 实验 12 复核与本机运行

在仓库根目录运行。方案与代码见 [c745c22](https://github.com/1dpy/vlm-token-lab/commit/c745c22) 和 [5526c3f](https://github.com/1dpy/vlm-token-lab/commit/5526c3f)。末层精度复算是在看到并列现象后追加的独立诊断。

## 只检查归档

准备 NumPy 和 requests 即可。下列命令无需下载视频或加载模型。

~~~powershell
python -m vlm_lab.temporal_results dev
python -m vlm_lab.temporal_results fresh
python -m vlm_lab.temporal_results revisit
python -m vlm_lab.temporal_precision
~~~

dev 是原有 12 对开发视频，fresh 是另外 120 个独立编号的原视频，revisit 是原有 72 对正反视频的复查。顺序以 design.json 为准。scores.csv 的 index 字段按源内问题从 0 开始计数，前两列共同定位一个问题。离线页面从 1 开始编号。records.json.gz 的 kept、links、swaps 由各压缩条件共享。只删除组不融合，关闭跨帧组仍保留分配关系与归一化分母，但对应跨帧残差置零。scales 与按原顺序筛出跨帧项后的 links 一一对应，表示投影后的残差长度与原长度之比。

验证器重新检查方法顺序、分数、选区、邻域关系、同坐标来源归零、复查组与原实验的分数、计时顺序、计时结果及整源重采样区间。原始题目及答案没有打包。仅用归档时，正确性依赖已保存的逐题判分。具备本地数据后给 temporal_results 追加 --local 可重新核对文件摘要、题目身份与参考答案。

## 在 GPU 上复现

按照[视频环境说明](07-replicate.md)准备 SmolVLM2-256M 和 TempCompass 的视频压缩包、多选题 parquet 文件。运行时会检查模型和数据文件摘要。每个问题只使用自己所在版本的八帧，视频内多问共用已编码的特征。计时阶段每次都重新编码。

~~~powershell
python -m vlm_lab.temporal_study dev
python -m vlm_lab.temporal_study fresh
python -m vlm_lab.temporal_study revisit
python -m vlm_lab.temporal_results fresh --local
python -m vlm_lab.temporal_precision --compute
python -m pytest -q
~~~

推理输出在 runs/temporal，逐源保存，已完成来源可以续跑。fresh 末尾会完成 108 次单请求计时。验证刚生成的 runs 目录且不改动归档时，可运行以下命令。

~~~powershell
python -c "from vlm_lab.temporal_results import *; a,d,t=load(Path('runs/temporal/fresh')); audit(a,d,t,True); print(summarize(a,d,t))"
~~~

仅在需要更新本地研究归档时使用 temporal_results 对应划分的 --pack 参数，它会核验该次运行并写入 examples/temporal。temporal_precision --compute 根据已归档的选区、连接与原始候选分数，在本地重新生成末层复算记录。运行时会重写 examples/temporal/fresh/readout.json，使用 runs/temporal/readout 下按源保存的中间结果续跑。使用不同环境复现时请另用新的工作副本。低精度算子、硬件和软件版本可能影响逐位复现。

## 离线页面和现场演示

~~~powershell
python -m vlm_lab.temporal_report --out runs/temporal.html
node tests/temporal_browser.cjs runs/temporal.html
python tests/run_browser.py
python -m vlm_lab.studio --open
~~~

浏览器测试需要 Node.js、Playwright 与 Edge。第二条命令断网检查 668 道题的帧加载与表格，第三条启动临时本机服务核验上传、模型切换、风机视频及餐具问题。实时页面选择“视频”和“跨帧投影”可上传新素材。离线页中的“新视频”可按改对、改错或并列筛选，展开末层精度明细能查看四列分数。回放页含数据集抽样帧，只在本机生成。
