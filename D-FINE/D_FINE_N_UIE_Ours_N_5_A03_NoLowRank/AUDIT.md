# A03–A05 源码审查与验收

源码位置相对于 D-FINE 项目根。原版 B0 使用 HG_Block 的 dense squeeze/excitation aggregation（src/nn/backbone/hgnetv2.py:201、242），HybridEncoder 进行投影和 FPN/PAN，DFINETransformer 用双尺度全局选取 300 个查询。N5 仍通过 DFINE 顺序调用 backbone、encoder、decoder。下表以 640 方图为例，批次维省略。

| 原 N5 位置 | 输入和输出 | 对应消融 |
|---|---|---|
| model.py:58 N5Backbone、low_rank.py:5 LowRankPointwise | stages[2].blocks[1] 和 stages[3].blocks[0] 的各两次 dense aggregation 改成 reduce→expand，空间尺寸不变，rank 96/128 | A03 用原 HGNetv2 初始化这两个 block，直接加载密集 COCO 参数 |
| model.py:71 N5Encoder | P4 512×40×40、P5 1024×20×20 经 rank 64 投影至 128 通道 | A03 恢复两层 1×1，保留原投影归一化 |
| model.py:25 NativeHFBridge.forward、84 N5Encoder.forward | P2 相位打包，P3 与上采样 T4 通过 CAF 融合，尺度选择及 refinement 产生 128×80×80 的 F3 和 128×40×40 的 Δ4。原 F4=T4+Δ4，F5 由该 F4 下采样并与上层特征融合 | A04 搭接公共 HybridEncoder 的双尺度 forward，PAN 运算保留，F5 值随输入变化 |
| model.py:134、154、174、190 N5Decoder | 步长 8/16/32，采样点 3/6/6。F3 objectness 预选 1024，再按分类最大 logit 取 100 个细尺度及 200 个联合粗尺度候选。未学习 query content 时 detach 选中 memory，bbox head 与 anchor 相加生成参考框 | A04 使用原双尺度初始化与全局选取，A05 直接对三尺度有效位置全局选取，沿用公共 decoder 的去噪拼接、detach 和头部 |
| criterion.py:82、127 N5Criterion | 匈牙利匹配，VFL/MAL、框回归和 HF 混合、local/FGL/DDF 及多层辅助监督；细尺度热图触发额外 Gaussian objectness 损失 | A03、A05 保留全部监督，A04 随 F3 移除专属监督 |
| weight_transfer.py、initialization.py、native_solver.py | 原 80 类 COCO 同形张量迁移，N5 对低秩层先 BN 加权 SVD，再用训练图像 32/8 校准和留出检查；三尺度采样器保留粗尺度槽位并派生细尺度槽位 | A03 无待分解层，A04 两尺度采样器直接加载，A05 沿用三尺度协议 |

表内 model.py 等短路径均属于 D_FINE_N_UIE_Ours_N_5。公共 decoder 的 anchors 与选取见 src/zoo/dfine/dfine_decoder.py:731 及 _select_topk、_get_decoder_input。A04、A05 都屏蔽无效 anchor，保证选中有效索引。每组均沿用训练 batch 8、累积 4、验证 batch 16、100 轮、AMP、seed 0、原 N5 AdamW 和最后阶段连续余弦衰减。DUO 使用 train/val，UTDAC2020 使用 train/test，各自继承原四类零基标注。运行报告记录迁移时额外键、缺失项及尺寸变化。

## 统一评估

服务器项目根执行。五模型使用同一脚本，传入该模型在目标数据集训练的 checkpoint。新组强制校验 architecture 与 experiment，原版旧 checkpoint 缺少可靠的数据集指纹，需要按实际训练记录选择文件。建议统一按验证 AP 选择权重并留存选择规则。DUO 的最终评估沿用 val，UTDAC2020 沿用既有 test 划分；若用这些划分选权重，应在论文中披露。

```bash
cd /T2007001/lyp/Mymodel/D-FINE
py=/T2007001/lyp/conda_envs/dfine_py310/bin/python
tool=D_FINE_N_UIE_Ours_N_5_A03_NoLowRank.evaluate_models
# model 取 baseline、n5、a03、a04、a05；dataset 取 duo、utdac2020
model=a03
dataset=duo
ckpt=output/D_FINE_N_UIE_Ours_N_5_A03_NoLowRank_DUO/best.pth
"$py" -m "$tool" "$model" "$dataset" "$ckpt" --mode accuracy
"$py" -m "$tool" "$model" "$dataset" "$ckpt" --mode params
"$py" -m "$tool" "$model" "$dataset" "$ckpt" --mode flops
"$py" -m "$tool" "$model" "$dataset" "$ckpt" --mode speed
"$py" -m "$tool" "$model" "$dataset" "$ckpt" --json "logs/$model-$dataset.results.json"
"$py" -m D_FINE_N_UIE_Ours_N_5_A03_NoLowRank.results logs/*.results.json
```

AP 取项目 CocoEvaluator 的 bbox stats[0:6]×100。按原图尺寸后处理，再与 COCO GT 比较；运行时校验 IoU 序列、maxDets 与原评估器面积区间，保留 COCO 在 32²、96² 边界的原生处理。无有效 GT 的负值写为 null，表内为 N/A。Params 计所有注册参数，按百万计。FLOPs 列为估计值，使用项目 tools/benchmark_latency.py:215 的 calflops 前向统计及人工算子补项，1 MAC 按 2 FLOPs 约定；JSON 分列原生 FLOPs、MACs、补项及估计总量。Deformable Attention 插值、DySample、CAF、Top-K/gather 和逐元素操作的覆盖不完整，勿作为精确总计算量。单张 640×640、FP32、同一 RTX 3090、eval/inference_mode。预载真实验证图像，CUDA Event 测前向及后处理，预热 50 次，计时 300 次取平均，FPS=1000/平均毫秒。

## 服务器验收状态

| 项目 | A03-DUO | A03-UTDAC | A04-DUO | A04-UTDAC | A05-DUO | A05-UTDAC |
|---|---|---|---|---|---|---|
| Python 语法 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |
| YAML 配置 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |
| Shell 语法 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 |
| 模型注册 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| 模型构建 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| 消融结构正确性 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| 预训练权重加载 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| 数据集加载 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| 前向传播 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| 检测损失 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| 梯度反传 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| 优化器更新 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| 真实训练迭代 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| Checkpoint 保存 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| Checkpoint 恢复 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| 验证推理 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |

已实际编译新增 Python、运行项目递归 YAML 合并函数对六套训练参数及路径做断言，并使用 Bash -n 校验六个训练脚本。本机缺少 torch，SSH 握手被拒绝。六组真实更新和五模型论文指标待服务器实测。每个目录 README 给出双数据集前台、后台、锁、日志、恢复、验证和性能测试命令。所有改动限于三个新增目录。

## DUO

| Model | mAP | mAP50 | mAP75 | AP-S | AP-M | AP-L | Params (M) | FLOPs (G) | Latency (ms/image) | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| D-FINE-N Baseline | | | | | | | | | | |
| Ours_N_5 | | | | | | | | | | |
| A03 – No Low-Rank | | | | | | | | | | |
| A04 – No NativeHFBridge | | | | | | | | | | |
| A05 – Global Top-300 | | | | | | | | | | |

## UTDAC2020

| Model | mAP | mAP50 | mAP75 | AP-S | AP-M | AP-L | Params (M) | FLOPs (G) | Latency (ms/image) | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| D-FINE-N Baseline | | | | | | | | | | |
| Ours_N_5 | | | | | | | | | | |
| A03 – No Low-Rank | | | | | | | | | | |
| A04 – No NativeHFBridge | | | | | | | | | | |
| A05 – Global Top-300 | | | | | | | | | | |

两表单位及缺失值口径见上文。空白表示待测。
