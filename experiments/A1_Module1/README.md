# A1-P · SDUQS 冻结原型

模型为连续训练的 RT-DETR-R18 第 135 轮 best.pt。模型指纹及参数见 [主配置](configs/P3.yaml)。只训练新增效用头，未训练检测模型，未使用 test。

- [实验结果](A1实验结果.md) 与 [研究结论](A1研究结论.md)
- [算法设计](A1算法设计.md) 与 [实验方案](A1实验设计.md)
- [代码修改说明](A1代码修改说明.md) 与 [操作手册](../../audit/A1/A1操作手册.md)
- [全部表格](tables) · [论文图表](figures) · [验证案例](visualization) · [脚本](scripts)

本地原始数据位于 runs/audit/A1，主方案在 runs/train/A1_R18_SDUQS_Prototype，消融放在其 P1、P2、P4、P5 子目录。不要用其他权重的缓存覆盖。基线版本 b5303772，提取版本 0df735c7，训练与评价版本 f792b9fb。完整提交见[历史](https://github.com/TleleT/Cell_Dect/commits/main/experiments/A1_Module1)。

## 表格口径

- supervision_statistics 以 split 和 target 区分数据及标签。group 为 all、scale、rank（每段300）、class（匹配 GT 类别，−1 未匹配）。n 为实际参与的查询数，nonzero 为标签>0 的数目，正率为 nonzero/n，零率为其补数，mean 为软标签均值。
- utility_training 记录每轮训练和验证 BCE、lr、MAE、MSE、Spearman、非零效用平均精度 PR_AUC 和各层平均绝对误差。utility_prediction 摘录各变体最低验证 BCE 轮，seconds 为训练循环秒数，peak 为进程峰值分配字节数，params 为头参数。utility_by_scale 与 calibration 是默认头的分层与等频分箱均值。不同监督的 BCE 不直接比较。
- model_comparison 合并正式检测、类别、尺寸、密度、阶段转移和查询替换。ablation_results 和三份 sensitivity 是其固定子集。AP50_95 为五类别在 0.50 到 0.95 每隔 0.05 的平均 AP。precision、recall 采用项目平滑平均 F1 最优点。TP50 与 one_class_R50 是全分数同类匹配计数及其占全部 GT 的比例。GE60 单独在≥60 个 GT 的图像重算。Tiny、Small 采用 D1 面积忽略 AP50，原图面积分别 <256、[256,1024)，先匹配本组 GT，正确命中非本组 GT 或未匹配且面积在组外的预测忽略。Tiny_R50 以全部 Tiny GT 为分母。不等同 COCO 官方尺度指标。
- enc 和 dec 分别对应被选中的编码候选与最终解码器。50、75 为组内存在至少一个达标框的 GT 比例，class50 另要求类别正确，均不限制一对一。Tiny_touch、Tiny_internal 按原图边距取整是否为零分组，统计末层定位覆盖。gain 和 lost 为相对 P0 逐 GT 的 0→1、1→0 数量，tiny 字段再限面积。foreground 是与任意 GT 达标的编码查询数，unique 是前景归属最大 IoU 后去重的 GT 数。duplicate=1−unique/foreground。P3、P4、P5 列是来源比例，与实验编号区分。swaps 是相对原生集合的每图换入数均值，changed 为发生换入的图片数。
- query_distribution 为各方法前 280、281–300、301–900 的融合分均值，reserve_max 为每图补充池最高融合分再平均，utility_max 为完整 P3 头尾池最高预测效用均值。swaps50、swaps95、max 是替换数中位数、95 分位和最大值。examples 为各方案各阶段事件的首个样本，id 为零基行号。
- bootstrap 给出默认头减基线的原始比例差和整图配对区间。baseline_reproduction 的 delta_pp 单位为百分点。efficiency 的 ms 为单次推理中位数，FPS=1000/ms，峰值单位为字节。pool_ms 包含排序、取特征与框回归，head_ms 含概率转换，sort_ms 含融合、替换与取回。详见实验结果。

gate.csv 按 S、U、V 分别统计每图原生末20的最低分、补充池最高分的均值、两者差的分位数及超过门槛的图像数。只有 V 行用于实际主方案。训练张量与预测采用 FP32。软件环境为 Python 3.11.14、PyTorch 2.8.0+cu129、CUDA 12.9、cuDNN 91002，RTX 5090。候选缓存按 image 和 rank 对齐，index 为原始位置，context=0 表示原生，1–30 表示每次20个尾部位置，match 为零基 GT 行或 −1，Y 按顺序为三种监督，observed 为是否参与解码。

latency.csv 为首选效率依据，交替顺序、预热20张、测100张，delta 为同图 P3 减 P0 的毫秒差。efficiency.csv 是较早的分阶段同步剖析，不能将其中前后顺序测得的 FPS 差当成加速。
