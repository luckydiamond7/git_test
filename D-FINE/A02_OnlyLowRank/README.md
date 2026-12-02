# A02_OnlyLowRank

以 D_FINE_N_Baseline 的 DUO、UTDAC2020 配置分别构建 HGNetv2-B0、HybridEncoder、DFINETransformer 和 DFINECriterion。A02DFINE 继承原 DFINE.forward，构建时只替换 model.py 中列出的 6 层。Backbone 仍输出 P4/P5，原双尺度 Decoder、原查询选择、HungarianMatcher、损失、梯度累积和两阶段训练均由 Baseline 实现。

Stage 3 第 2 个 HGBlock 的两层 aggregation 使用 rank 96，Stage 4 第 1 个 HGBlock 的两层使用 rank 128，P4/P5 的两层输入投影各用 rank 64。每个 1×1 用无偏置 reduce、expand 串联，保留外围归一化与激活。COCO 初始化沿用原 Baseline 的权重匹配和分类头处理，六个目标卷积额外调用原 N5 的 BN 加权 SVD 转为低秩因子。为单独考察结构，这组不采用原 N5 使用训练图像的二次子空间校准。比较时注明此初始化口径。

在服务器项目根目录运行，每次选择一个数据集：

```bash
cd /T2007001/lyp/Mymodel/D-FINE
mkdir -p logs
nohup bash A02_OnlyLowRank/train_duo.sh >> logs/A02_OnlyLowRank_DUO.log 2>&1 < /dev/null &
nohup bash A02_OnlyLowRank/train_utdac2020.sh >> logs/A02_OnlyLowRank_UTDAC2020.log 2>&1 < /dev/null &
tail -f logs/A02_OnlyLowRank_DUO.log
# 续训
bash A02_OnlyLowRank/train_duo.sh --resume
# 全量检测评估（选择实际已保存的阶段权重）
bash A02_OnlyLowRank/train_duo.sh --test-only output/A02_OnlyLowRank_DUO/best_stg2.pth
bash A02_OnlyLowRank/train_utdac2020.sh --test-only output/A02_OnlyLowRank_UTDAC2020/best_stg2.pth
# 与 A03–A05 统一评估：六项 AP、总参数量、FLOPs 估计及含后处理的单图延迟和 FPS
py=/T2007001/lyp/conda_envs/dfine_py310/bin/python
for ds in duo utdac2020; do
  "$py" -m A02_OnlyLowRank.evaluate a02 "$ds" "output/A02_OnlyLowRank_${ds^^}/best_stg2.pth" --json "logs/a02-$ds.results.json"
done
```

模型依赖原 N5 的 low_rank.py 和原版 Baseline。统一性能测试另需 A03_NoLowRank 目录下的 evaluate_models.py。每个数据集的正式输出独立，评估输出单独保存。
