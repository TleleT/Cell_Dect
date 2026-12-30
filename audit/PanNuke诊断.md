# PanNuke 数据与候选覆盖诊断

## 初审记录

GitHub main 8cdfc8f，依据 datasets/PanNuke/conversion_summary.json 和两棵完整 Git 文件树。7,901 个 JPG 与 7,901 个 TXT 按划分和同名路径全部对应，JPG 的 Git 对象 ID 无重复。343 个空文件与转换摘要的空图数量一致。不同编码的同一图像、相邻切片及患者级重复仍需另查。

|划分|图像|摘要实例|空标签|单图中位数|P95|P99|峰值|峰值文件|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|train|2656|63218|116|20|57|94|276|fold1_1063|
|val|2523|59872|113|20|61|103|289|fold2_0932|
|test|2722|66654|114|20|61|102|214|fold3_1005|

非空文件大小均符合 46n−1 字节。按抽样确认的固定行宽估算每图行数，三折分别加总与摘要相符。分位数采用最近秩，最大文件分别直接读取得到 276、289、214 行。正式统计使用下方 audit 逐行复核，分位数采用 NumPy 线性插值。没有核对原始 masks.npy，不能据此确认实例提取准确性。测试集只做完整性检查，模型选择使用 val。

## 服务器操作

在服务器仓库根目录同步后执行。输出目录须为新目录，重复实验请换后缀。

```bash
cd /data/txl/projects/CellDetection
git pull --ff-only origin main
/data/txl/envs/celldect/bin/python audit/pannuke.py audit --out runs/audit/data01
```

使用项目内 datasets/PanNuke，可用 --data 指向其他相同结构的转换目录。审查需要 numpy、scipy、opencv-python、PyYAML。检查 audit.json 的 issues，非空时程序返回失败，异常样本可能未计入统计。images.csv 提供每图各类数量，PNG 为带类别编号的示例。宽、高、面积、最近框中心距离与最大邻框 IoU 均基于原始 256 像素坐标，邻域量排除单核图和空图。重复像素需人工复核。转换时若要确认边界和类别，仍需回查原始实例掩膜。

## 固定排序诊断

使用同一项目训练的 PanNuke 五类 best.pt。若训练目录有自动编号，替换下方路径。没有五类权重时先完成数据审查与基线训练。

```bash
/data/txl/envs/celldect/bin/python audit/pannuke.py topk --weights runs/train/pannuke_rtdetr_r18/weights/best.pt --out runs/audit/query01
```

默认 val，640，cuda:0。可加 --limit 20 读前 20 张排查环境，不能用这个子集报告性能。可指定 --device cpu --imgsz 512 --k 100 200 300 600。settings.json 记录运行设置及超过有效候选数量而跳过的 K。默认每张图单独推理，固定模型原生 Query 数。适用于本项目标准 RTDETRDecoder，额外回归全部位置会增加开销，请勿用此脚本测 FPS。

- per_image.csv 按图和阶段记录计数。coverage.csv 汇总全部、空图、1–59 个核和至少 60 个核的子集，60 为探索性界限。各覆盖率分母为组内 GT 总量，空组无分母时留空。
- top_K 用同一次前向的 Encoder 分类 logits 最大值，按稳定降序选有效锚点的前 K 项。all_valid 使用全部有效位置。stride 列为这些阶段的入选数量，其他阶段的零为未统计。实际模型未显式在排序前排除无效锚点，且并列分数顺序可能不同，应对照 native_encoder。
- native_encoder 为模型实际送入 Decoder 的初始框。decoder_all 为同次原生查询的最终预测，decoder_filtered 再按 --conf 过滤（默认 0.25）。扫 K 只作用于候选分析，不改变网络。需独立训练或修改推理才能比较不同 K 的最终 AP。
- hit30、hit50 为至少有一个候选达到指定 IoU 的独立 GT 数。class50 另要求最高分类与 GT 相同。center 为框中心距离不超过 --radius（默认原图 12 像素）的覆盖数。这些指标允许一个候选覆盖多个 GT，不能当作一对一召回率、掩膜质心 F1 或 AP。
- foreground 为最佳 IoU ≥ 0.5 的候选数。每个前景候选只归属最佳 GT，repeats 是每个 GT 除首个之外的归属数量之和。repeat_fraction 为 repeats / foreground。重复率随 K 增长很常见，要在相同 K 下对比。

先看 dense 组 all_valid 与 top_300 的 hit50_coverage 差距。差距大提示排序仍有改进空间，差距小且两者都低时先查初始框尺度与定位质量。再看 native_encoder、decoder_all 和 decoder_filtered 的差值区分解码和置信度过滤影响。结合 class50 判断分类损失。不同阶段的差值仅作诊断，不能直接推出因果。
