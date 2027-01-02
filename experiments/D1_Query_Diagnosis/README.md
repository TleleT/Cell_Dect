# D1 · PanNuke 多尺度候选与查询选择

2027-01-02，RT-DETR-R18。完成两份 B0 权重的全验证集诊断。**同样约 94.5% 的末层定位覆盖，可能来自完全不同的尺度分工。** 固定 P4 配额无法稳定提高精度。下一步建议开发 A1 尺度条件的解码收益重排，目前仅给出设计。

|阅读目的|入口|
|---|---|
|先看结论和 14 个问题|[D1 研究结论](D1研究结论.md)|
|查表和核对 B0|[D1 实验结果](D1实验结果.md) · [双模型对照](tables/baseline_comparison.csv)|
|选算法和消融|[创新方向建议](D1创新方向建议.md)|
|复核指标和对照|[实验设计](D1实验设计.md) · [字段说明](字段说明.md)|
|复现实验|[操作手册](../../audit/D1/D1操作手册.md) · [代码修改说明](D1代码修改说明.md)|
|查阅产物|[主表](tables) · [辅助表](tables/previous) · [仅限 GT 辅助分析](tables/GT_assisted_Oracle) · [配置](configs) · [绘图代码](../../audit/D1/figures.py)|

![两份权重的入选比例](figures/12_comparison.png)

## 数据与运行

- 工作目录为 /data/txl/projects/CellDetection，使用 /data/txl/envs/celldect/bin/python 和仓库内 ultralytics。核对了 audit/操作手册.md、PanNuke诊断.md、pannuke.py、b0.py、两份 B0 归档、训练入口、模型和数据 YAML、检测头及项目评价器。
- 两张 RTX 5090 均有其他任务。运行采用低优先级 CPU，GPU 分配为 0，未终止其他进程。提取采用六分片，每片两线程，eval、FP32、无增强、无梯度，256 方图转 640，原图坐标计算几何误差。不训练、不访问测试集、不修改 B0、数据或模型源码。未使用初始预训练权重作为模型。
- 原始记录在 runs/audit/D1/{continuous,previous,comparison,logs}。本地 logs/state 记录时间，logs/main.log、分片日志和 logs/post.log 分开保存。2027-01-02 14:55:37 启动，15:10:37 完成主模型提取，15:19:58 完成辅助提取，15:27:49 汇总退出码为 0，后台流程用时 32 分 12 秒。AP 配对区间为独立附加流程。原始缓存与完整日志不上传。
- 每个模型 2,523 张图，59,872 个 GT。前景和覆盖以 IoU≥0.5 为主。所有图表与案例均出自 val；例图右下角红色为 GT，黄色为最佳定位框。候选示意图允许多个框重叠，正式 AP 采用原分数。PDF 保留矢量标注，照片与二维直方图为栅格。

|来源|best.pt 相对路径|SHA-256|
|---|---|---|
|主|runs/train/pannuke_rtdetr_r18_b0_continuous/weights/best.pt|67f003abf764f1a0d511e26914f2fe390080e351f879b81163b92436f99d3434|
|辅|runs/train/pannuke_rtdetr_r18_b0/weights/best.pt|0d69a61b05eeff21f3160660b6281d24bb8edbd138a1d791dd7c416e037dabb2|

## 论文图表

[图 1 分层](figures/01_levels.pdf) · [2 互斥集合](figures/02_intersections.pdf) · [3 分数](figures/03_confidence.pdf) · [4 联合密度](figures/04_score_iou.pdf) · [5 首次排名](figures/05_rank.pdf) · [6 误差反事实](figures/06_counterfactual.pdf) · [7 边界](figures/07_border.pdf) · [8 参考框](figures/08_anchor.pdf) · [9 联合分组](figures/09_joint.pdf) · [10a 预算](figures/10_budget.pdf) · [10b 检测](figures/10_decoder.pdf) · [11 Oracle](figures/11_oracle.pdf) · [12 权重对照](figures/12_comparison.pdf) · [13 逐步替换](figures/13_replacement.pdf)

[密集图](visualization/Dense.png) · [内部 Tiny](visualization/Tiny.png) · [触边 Tiny](visualization/Edge.png) · [案例索引](visualization/examples.csv)。案例按条件取首张，只展示机制，不能代表频率。

## 版本

开始版本 2d42c4df。按提交顺序为 [820fa272 提取与小样](https://github.com/TleleT/Cell_Dect/commit/820fa272167f01058d6bb7c431f5cb9bfbaf0951)、[25b2a9af 统计及评价](https://github.com/TleleT/Cell_Dect/commit/25b2a9afc5a880efe4f4753735af5cb301ad6187)、[94dc0983 配对及传递](https://github.com/TleleT/Cell_Dect/commit/94dc0983207d9dc5ad8f8ceac50e736f2954c3e7)、[add00d8b 探索性 AP 区间](https://github.com/TleleT/Cell_Dect/commit/add00d8b3e926e1776f0d2ed52e6c448bb6aca46)、[852f9036 分组样本量标注](https://github.com/TleleT/Cell_Dect/commit/852f9036a84f4269475746d22b4a429d9798162c)。分片 JSON 中 commit 为完成写盘时版本。提取启动后并行完善了离线统计与绘图，提取和查询路由代码未变动。最终归档见[目录提交历史](https://github.com/TleleT/Cell_Dect/commits/main/experiments/D1_Query_Diagnosis)。
