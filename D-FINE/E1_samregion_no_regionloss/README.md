# E1：SAM 分区域调制，无区域损失

本目录的训练脚本和配置分别面向 DUO、UTDAC2020。共享实现、源码核查、四组训练、验证和六组评估命令见 `../E0_no_samregion/README.md`。

E1 必须具备检测数据和 LSUI 的真实 SAM 缓存；缺失、原尺寸错误或 RLE/PNG 不一致会报错，不回退到全图区域。正常同步缩放允许。增强器和检测器结构复用 Ours_6，联合损失只保留原全局分量。

与 E0 共用同一数据集和种子的完整初始文件。运行：

```bash
bash E1_samregion_no_regionloss/train_duo.sh --initial-state output/ablation_initial/DUO_seed0.pth
bash E1_samregion_no_regionloss/train_utdac2020.sh --initial-state output/ablation_initial/UTDAC2020_seed0.pth
```

本地仅完成静态及协议检查，真实训练和性能指标未验证／未测。
