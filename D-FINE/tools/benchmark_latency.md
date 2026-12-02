# 已训练消融模型的 Latency / FPS 补测

无需重新训练，也不修改原训练/测试脚本。新增 benchmark_latency.py 只构建模型、strict 加载已训练权重、预载验证图片、预热和重复推理，不构造 Solver、损失或优化器。

在服务器 `/root/sqwu/D-FINE` 中运行。先激活原训练环境，上传新增的 tools/benchmark_latency.py。

服务器实际项目根目录不同时，在实际 D-FINE 目录运行。数据不在原配置目录时，使用 `--data-root` 替换验证数据根目录；保留配置的 split 和标注文件名，不修改原配置。例如用户服务器路径：

```bash
cd /T2007001/lyp/Mymodel/D-FINE
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python tools/benchmark_latency.py \
  --experiment baseline_join --dataset duo \
  --data-root /T2007001/lyp/Mymodel/D-FINE/data/DUO \
  -r output/D_FINE_N_UIE_Ours_Baseline_join_DUO/best_stg2.pth --flops
```

此配置会读取 DUO/images/val、DUO/annotations/instances_val_zero_based.json，以及增强组需要的 DUO/images/val-regions。这里只确认了用户提供的根目录；实际子目录由脚本运行时核验。

## 单组示例：Baseline_join / DUO

```bash
cd /root/sqwu/D-FINE
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python tools/benchmark_latency.py \
  --experiment baseline_join --dataset duo \
  -r output/D_FINE_N_UIE_Ours_Baseline_join_DUO/best_stg2.pth \
  --output logs/latency/baseline_join_duo_fp32.json
```

终端直接输出 `Params=实际参数量 M | Latency=实际测量值 ms/image | FPS=实际测量值`；本地未生成或虚构速度数值。不需要 JSON 时去掉 `--output` 参数即可。

Params 统计全部模型参数（包含被冻结的参数，不包含 buffer、损失网络或优化器）；增强组同时输出增强器和检测器的参数量。默认统计 deploy 转换后的参数，与默认测速图一致；`--graph eval` 则统计转换前模型。可选 JSON 同时记录转换前参数量，方便区分论文中的训练结构/部署结构口径。

## 其余组：统一参数逐组补测

若还需要 FLOPs，在同一测速命令加 `--flops`：

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python tools/benchmark_latency.py \
  --experiment baseline_join --dataset duo \
  -r output/D_FINE_N_UIE_Ours_Baseline_join_DUO/best_stg2.pth --flops
```

终端汇总显示 Params(M)、FLOPs(G)、Latency(ms/image)、FPS，不保存 JSON。FLOPs 使用项目依赖 calflops，并沿用 N_5/Ours_6 对动态采样、区域统计等自定义操作的保守运算余量；它是估计量。对全部实验统一使用此入口再比较，不要混用旧版只含 calflops 的数值。FLOPs 在测速结束后于模型 CPU 副本计算，不影响已经测得的延迟；只统计模型，不计后处理或离线 SAM 分割。

| --experiment | 对应实验目录 |
|---|---|
| baseline | D_FINE_N_Baseline |
| n5 | D_FINE_N_UIE_Ours_N_5 |
| ours6 | D_FINE_N_UIE_Ours_6 |
| no_join | D_FINE_N_UIE_Ours_6_no_join |
| baseline_join | D_FINE_N_UIE_Ours_Baseline_join |

默认使用各组当前 DUO 配置中的 output_dir/best_stg2.pth。若服务器权重另存了目录，通过 `-r` 指定实际权重；若训练时使用了其他配置，通过 `-c` 指定原训练配置。权重必须是完整已训练 checkpoint，不能用 COCO 初始化权重或单独导出的 *_uie.pth。

```bash
cd /root/sqwu/D-FINE
for experiment in baseline n5 ours6 no_join baseline_join; do
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python tools/benchmark_latency.py \
    --experiment "$experiment" --dataset duo \
    --output "logs/latency/${experiment}_duo_fp32.json" || break
done
```

UTDAC2020 把 `--dataset duo` 改成 `--dataset utdac2020`，同时更换输出 JSON 的文件名。每个实验一个新进程，避免自定义注册类或配置相互影响。

## 默认统计口径

- batch=1，输入尺寸取配置 eval_spatial_size，现有配置为 640×640。
- 使用排序后前 16 张真实验证图片，测量前加载到 GPU；SAM 增强组同时加载对应区域 mask，并按实际数据管线缩放、压缩区域 ID。
- FP32，TF32 关闭，cudnn.benchmark 开启，4 个 CPU 线程。
- 先预热 50 次，再测量 300 次。每次使用 CUDA 同步的墙钟时间，包含前向中的 CPU 调度及 GPU 执行。
- graph=deploy：使用项目已有 detector.deploy() 融合部署结构，与现有 Params/FLOPs 的部署口径对齐。若想测原验证结构，所有组统一加 `--graph eval`。
- 默认优先使用 checkpoint 的 EMA 权重，无 EMA 则用 model 权重，与常规验证选权重方式一致。可指定 `--weights model` 或 `--weights ema`。
- 增强组完整计入增强器→检测器；baseline/N_5 只计入各自检测器。均不计图片读取、缩放、传输、离线 SAM 分割、损失和反传。
- 默认不计后处理；若希望计入，各组统一加 `--postprocess`。即使计入后处理，仍不能把它称为含文件读取和离线分割的系统总耗时。
- FPS=1000/平均 Latency(ms)，这是 batch1 串行推理速度，不是大 batch 或并发吞吐量。

可使用 `--precision amp` 统一测试混合精度；SAM 增强器仍按原代码保留 FP32 区域统计计算，结果报告会注明。不要把不同精度/graph/后处理范围的结果放在同一列比较。

## 结果保存及实验记录

JSON 记录平均/中位数/P95/标准差、每次原始耗时、GPU/框架版本、输入样本、SAM 区域数量、权重选择及统计范围。只写新文件，拒绝覆盖已有报告；也不改 checkpoint 和原训练日志。

测速时让 GPU 空闲，不要同时训练其他模型。建议完整跑三轮、每轮换一个 JSON 文件名，检查波动再报告结果。论文应注明硬件、batch、尺寸、精度、部署图、后处理范围，以及不含离线 SAM 分割。

本机验证范围：语法和命令行入口；没有 PyTorch/服务器数据，实际权重加载和速度数值待服务器执行。
