# B0 · PanNuke RT-DETR-R18

本次运行在服务器项目目录使用 /data/txl/envs/celldect/bin/python。训练启动时 HEAD 为 567a2f5889b60c07e5eb81af761135e729979aac，本目录所在的首次 B0 提交补录启动脚本和运行时用到的验证兼容修复。NumPy 2.4.6 已移除 trapz，AP 计算改用等价的 trapezoid，旧版本仍兼容。未改变模型、损失、匹配和数据划分。

## 执行

在仓库根目录运行。已有训练时不要重复启动。下例使用物理 GPU 1，重跑前检查设备与同名输出。两条后台命令之间须等待 runtime.json 生成并确认 PID 正确。

```bash
mkdir -p runs/b0_control
git rev-parse HEAD > runs/b0_control/code_commit
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
export B0_MEMORY_FRACTION=0.25
nohup setsid /data/txl/envs/celldect/bin/python -u experiments/train_baseline_r18.py >runs/b0_control/train.log 2>&1 </dev/null &
# 确认 runs/train/pannuke_rtdetr_r18_b0/runtime.json 已生成后执行
nohup setsid /data/txl/envs/celldect/bin/python -u experiments/finish_b0.py >runs/b0_control/finish.log 2>&1 </dev/null &
```

训练输出位于 runs/train/pannuke_rtdetr_r18_b0。首轮前核对五类参数迁移和数据数量。原始 YAML 的 nc=80 在训练时由数据集重设为 5。实际参数见 runtime.json 和 args.yaml。查询 300，解码 3 层，输入 P3/P4/P5。AdamW，批量 4，梯度累积 1，梯度裁剪范数 0.1。warmup_epochs 在本项目表示迭代上界，索引 0 至 2000，偏置组从 0.1 开始，其余组从 0 开始。每轮 664 步。种子为 0，grid_sampler_2d_backward_cuda 仍有非确定性。

本次和后续实验使用 save=True 与 save_period=-1。只保存 best.pt 和 last.pt，所有训练权重留在服务器。意外中断保留断点，框架在最终验证前会移除优化器状态。训练返回、300 行有限指标与 success.json 校验通过后，依次运行前 20 张和全部 2523 张验证图，完整诊断要求 59872 个 GT。失败时检查 finish.log，不覆盖已有目录。完整报告导出后再核对最佳权重哈希并删除本次 last.pt。仅同步 export.json 清单内的小文件。远程认证或分支检查失败时清单保留，使用 GitHub 连接核对后同步，禁止强推。

## 诊断口径

正式输出在 runs/audit/pannuke_rtdetr_r18_b0，冒烟检查目录追加 _smoke20。保留 audit/pannuke.py 原有命令。audit/b0.py 对每张 256×256 图缩放到 640 后仅做一次 eval 前向。有效锚点按最大类别 logit 稳定降序取嵌套前缀。原生选择用模型实际输出，并校验索引、框与分数。只读钩子重建各层并核对末层。Decoder 的 P3 至 P5 表示查询的来源层。最终过滤采用最高类别概率严格大于 0.25，仅用于诊断。正式验证精度取最佳检查点保存的验证指标。

gt_coverage.csv 用文件名和从 0 开始的标签行序号标识 GT，列为各阶段覆盖标志。定位阈值取 IoU 0.3、0.5、0.75，类别一致要求同一候选 IoU 至少 0.5 且预测类别正确。中心距离按原图 12 像素计算。阶段转移以 0.5 为准，后缀 _class 表示类别一致。覆盖允许一对多。前景候选最佳 IoU 至少 0.5，每个前景只归属其最大 IoU 的 GT。重复率为多余归属数除以前景数，利用率为独立归属 GT 数除以查询数。分母为零时留空。分组按 GT 汇总，空图保留候选统计。每图数据、逐 GT 数据留在服务器。

密度分为 0、1 至 59、60 至 99、至少 100，并额外汇总至少 60。自定义尺度按原图框面积以 256、1024、4096 平方像素为左闭分界。案例为按文件名排序的首张 Normal 和 Dense 图。类别和置信度影响可重叠。分组毛损失只用来定位待核查阶段，须同时查看找回数与最终漏检。

## 中断恢复

首次运行在第 30 轮遇到物理 GPU 1 剩余显存不足，已完成的 29 轮保留。确认旧进程退出并核对 last.pt 与结果行数后，原训练命令末尾增加 --resume，改用新日志。独立入口显式恢复原训练模型、AdamW、EMA 和更新步数，避免通用加载逻辑把 EMA 当作训练模型。绝对轮次决定学习率。保持原始 args.yaml，runtime.json 的 resumptions 记录恢复位置。断点不包含随机数生成器和采样器状态，不能保证与不中断时完全相同。每轮回收不可达 Python 对象，记录当前分配和进程峰值。恢复进程写入新 PID 后重新启动等待脚本。缺失成功标记时不运行正式诊断。

第 58 轮再次遇到 GPU 1 显存不足。第 30 至 57 轮结束时张量显存均稳定在约 439 MiB。第二次恢复后继续回收 Python 对象，但去掉手动 empty_cache，让 PyTorch 复用缓存。下次只在 CUDA OOM 后尝试恢复，连续两次没有新完成轮次则等卡空闲。实际服务器执行的是 runs/b0_control/retry.sh，归档版 experiments/recover_b0.sh 改为按脚本目录定位项目并按 GPU 1 查询 UUID。仅在原进程退出、等待进程已停止且 runs/b0_control/current 记录原 PID 与日志路径时使用。此脚本在恢复成功后自行调用 finish_b0.py。

## 连续复现实验

独立入口 experiments/continuous_b0.py 在本机以用户级 systemd 服务 celldect-b0-continuous 运行。每 10 秒检查两卡，要求连续 120 秒利用率至多 5%、可用显存至少 28000 MiB，且没有其他计算任务（仅允许本机已核实的两个常驻平台服务，各不超过 1700 MiB）。不设置独占模式，不能阻止其他进程之后申请显存。训练使用单张卡，分配上限 25%。每轮回收 Python 对象，保留 PyTorch 空闲缓存供下轮复用，结束后正常释放。该行为仅在 B0_CONTINUOUS=1 生效。

从原始 R18 预训练权重启动，不读取此前训练断点。新训练、诊断和汇总目录分别在原路径末尾添加 _continuous。runs/b0_continuous_control/status.json 记录排队和执行状态，train.log 与 finish.log 分别记录训练和诊断。要求同一进程完成连续的 1 至 300 轮，权重验证、20 图和完整验证集诊断均通过后才清理 last.pt。失败保留现场，不使用断点拼接结果。原 B0 保持不变。

连续实验在训练进程导入模型前预热原生 CUDA 分配器。按上一轮稳定占用约 4 至 5 GiB，将可复用缓存目标定为 6144 MiB，其中小块池 256 MiB，大块池 5888 MiB。预热张量随即释放回缓存。预热后核对缓存量并重置峰值统计，runtime.json 记录预热结果，progress.jsonl 逐轮记录保留量与活跃分配量。该缓存未获得系统独占保障，且 CUDA 上下文等开销单独占显存。若启动时显存不足或缓存量未达标则不开始训练。

2027-01-01 连续实验实际启动时，GPU 1 有评估进程，空闲 27172 MiB。用户要求直接启动，服务设置 B0_START_GPU1=1，跳过默认空闲队列，仅在启动瞬间检查 GPU 1 至少空闲 12288 MiB。其余预热、训练和验收条件保持不变。
