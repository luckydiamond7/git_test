# D_FINE_N_UIE_Ours_Baseline_join

原版 D-FINE-N 检测器 + SAMRegionEnhanceNet，联合损失严格为 Detection Loss + Enhancement Loss。
SAM 增强网络、增强损失和 LSUI paired dataset 沿用 Ours_6；不使用 detector_n5。
详细逐文件审查、路径依据、修改记录、优化策略、梯度路径和测试表见 [AUDIT_REPORT.md](AUDIT_REPORT.md)。

训练仅在服务器 /root/sqwu/D-FINE 进行。大文件仅位于服务器是预期情况。
本机已通过 Python 语法、引用路径和共享实现等价检查；尚未完成真实训练验收。

## 先在服务器验证

```bash
cd /root/sqwu/D-FINE
bash D_FINE_N_UIE_Ours_Baseline_join/verify_dual_dataset.sh
```

覆盖 DUO/UTDAC2020：真实数据预检、FP32/AMP 两条梯度来源、联合参数更新、实际 fit、验证、保存和加载测试。
验证结果位于本组 validation/server_时间戳_PID，不覆盖正式实验。
VGG19-BN 损失需要服务器已有 torchvision 权重缓存或可下载，不能用随机损失网络替代。

## 正式训练

```bash
cd /root/sqwu/D-FINE
mkdir -p logs
nohup bash D_FINE_N_UIE_Ours_Baseline_join/train_duo.sh >> logs/D_FINE_N_UIE_Ours_Baseline_join_DUO.log 2>&1 < /dev/null &
```

UTDAC2020：

```bash
nohup bash D_FINE_N_UIE_Ours_Baseline_join/train_utdac2020.sh >> logs/D_FINE_N_UIE_Ours_Baseline_join_UTDAC2020.log 2>&1 < /dev/null &
```

前台运行去掉 nohup 和重定向，直接 bash 对应脚本。续训在脚本后加 --resume；默认加载该实验 output 目录的 last.pth。
脚本支持 flock、防覆盖、PID、异常退出和完整数据预检。DUO-small 也提供 train_duo_small.sh。
训练 batch=8、验证 batch=16、100 epochs，每物理 batch 更新一次；原 baseline accumulation=4，与本组有训练协议差异，需在实验比较中披露。

源码和脚本均放在本目录；训练模型沿用全局 src，不修改其他实验。
