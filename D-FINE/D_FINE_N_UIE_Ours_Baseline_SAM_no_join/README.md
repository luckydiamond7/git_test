# D_FINE_N_UIE_Ours_Baseline_SAM_no_join

## 实验结构

原版对照在本仓库中的实际目录为 `D_FINE_N_Baseline`。两个入口 YAML 分别继承该目录的对应数据集配置，经由公共配置构建 `DFINE → HGNetv2(B0) / HybridEncoder / DFINETransformer`。检测头、`DFINECriterion`、`HungarianMatcher`、后处理、Baseline 检测更新循环、调度器、EMA 与 COCO 评估均复用原实现。继承 AMP、AdamW（检测器 2e-4，骨干 1e-4）、训练/评估物理 batch 8/16、累积 4、100 轮和第 90 轮增强策略切换。首次训练沿用 Baseline `--tuning` 初始化接口加载项目内 COCO 预训练检测器，并关闭额外的 HGNetv2 独立预训练加载，与 Baseline 使用 tuning 时的行为一致。

`SAMRegionEnhanceNet` 复用 Baseline_join 中与 Ours_6 代码相同的实现。Ours_6 的包初始化会注册 N5 检测器，因此通过 Baseline_join 的增强模块导入。磁盘上的 SAM 区域分割缓存提供整数区域 ID。复用 Baseline_join 的 `region_data.py`，区域掩码、RGB 与检测框同步执行几何增强，掩码保留整数 ID。Baseline 对 RGB 缩放至 640×640，并转换为 FP32 [0,1]，保持原有的训练增强和评估变换。当前继承配置没有 Mosaic、MixUp、ImageNet 标准化或多尺度批次插值。增强器以 FP32 接收 BCHW RGB 和 BHW 区域图，在内部按需补齐至 4 的倍数再裁回原尺寸。最终增强结果裁剪至 [0,1]，保持 RGB 和空间尺寸。该步骤发生在组批后、原版检测器前，训练和评估共用。

增强器单独置于 eval，所有参数冻结，并在 no_grad 下执行。优化器和 EMA 按原版方式基于检测器创建，训练目标完全由原版检测损失构成。训练 checkpoint 保留 Baseline 原有模型、优化器、EMA、调度器、轮次及启用时的 AMP scaler 状态，同时记录 SAM 文件路径与 SHA-256。恢复及评估校验权重内容哈希，允许同一文件搬迁，增强权重本身由原文件提供。

| 实验 | 检测器 | SAM | 优化目标与梯度 |
|---|---|---|---|
| Baseline | 原版 D-FINE-N | 无 | 检测损失更新检测器 |
| Ours_6_no_join | Ours6N5 | 可训练 | 检测与 LSUI 增强分别优化，检测输入的增强图已截断梯度 |
| Baseline_join | 原版 D-FINE-N | 可训练 | 联合优化检测与增强，检测梯度可回传 SAM |
| 本实验 | 原版 D-FINE-N | 预训练并冻结 | 检测损失更新检测器，SAM 仅前向 |

`detector_n5` 中，`model.py` 定义改进骨干、编码器和解码器，`caf.py` 定义融合模块，`dysample.py` 定义动态上采样，`low_rank.py` 定义低秩投影，`scale_selection.py` 定义尺度选择，`criterion.py` 定义改进损失，`initialization.py` 和 `weight_transfer.py` 服务于改进结构初始化与转权重，`__init__.py` 导入模型注册。本实验通过原版 YAML 和 `src.zoo.dfine` 公共实现构建检测器。增强网络文件只导入 PyTorch，区域数据文件只使用原版 COCO 数据集、组批和图像变换工具。

## 数据与权重

服务器根目录为 `/T2007001/lyp/Mymodel/D-FINE`，使用 `/T2007001/lyp/conda_envs/dfine_py310/bin/python`，默认 GPU 编号 0。以下路径均相对于服务器项目根目录。

| 数据 | 训练图像与 COCO 标注 | 评估图像与 COCO 标注 | 区域目录 |
|---|---|---|---|
| DUO | `data/DUO/images/train` · `data/DUO/annotations/instances_train_zero_based.json` | `data/DUO/images/val` · `data/DUO/annotations/instances_val_zero_based.json` | `train-regions` 与 `val-regions`，均在 `data/DUO/images` |
| UTDAC2020 | `data/UTDAC2020/images/train` · `data/UTDAC2020/annotations/instances_train2017_zero_based.json` | `data/UTDAC2020/images/test` · `data/UTDAC2020/annotations/instances_val2017_zero_based.json` | `train-regions` 与 `test-regions`，均在 `data/UTDAC2020/images` |

区域目录须含 `regions/<图像名>.json` 及 JSON 指向的掩码。启动时核对数据路径及 COCO ID/类别名映射，逐样本读取时核对区域文件、标签 ID 和尺寸。DUO 使用 Baseline 的 val 划分做验证/测试。UTDAC2020 使用 Baseline 的 test 划分及配套 val 标注做验证/测试。

检测器权重 `weights/dfine_n_coco.pth` 已在本地副本发现。SAM 默认文件 `UIE_Net2/outputs/SAMRegionEnhanceNet/best_psnr.pth` 来自现有增强训练及实验脚本的文件位置，服务器存在性待核实。若服务器上的同一预训练 SAM 权重另存，设置 `SAM_CHECKPOINT=/服务器上已核实的文件绝对路径` 再执行脚本。两个训练脚本都会在启动时检查实际文件并加载。请先同步本目录到服务器的项目根目录。

## 服务器命令

```bash
cd /T2007001/lyp/Mymodel/D-FINE
exp=D_FINE_N_UIE_Ours_Baseline_SAM_no_join
mkdir -p logs

# 语法检查
for script in "$exp"/*.sh; do bash -n "$script" || break; done

# 各使用 4 个真实训练 batch 验证一次有效优化步，串行使用同一 GPU
bash "$exp/train_duo.sh" --verify
bash "$exp/train_utdac2020.sh" --verify

# 前台训练，日志追加
bash "$exp/train_duo.sh" 2>&1 | tee -a "logs/${exp}_DUO.log"
bash "$exp/train_utdac2020.sh" 2>&1 | tee -a "logs/${exp}_UTDAC2020.log"

# 后台训练，每个数据集选择前台或后台其中一种启动方式
nohup bash "$exp/train_duo.sh" >> "logs/${exp}_DUO.log" 2>&1 < /dev/null &
nohup bash "$exp/train_utdac2020.sh" >> "logs/${exp}_UTDAC2020.log" 2>&1 < /dev/null &

# 查看日志及进程
tail -n 100 -f "logs/${exp}_DUO.log"
tail -n 100 -f "logs/${exp}_UTDAC2020.log"
ps -ef | grep '[D]_FINE_N_UIE_Ours_Baseline_SAM_no_join'

# 从 last.pth 恢复
bash "$exp/train_duo.sh" --resume 2>&1 | tee -a "logs/${exp}_DUO.log"
bash "$exp/train_utdac2020.sh" --resume 2>&1 | tee -a "logs/${exp}_UTDAC2020.log"

# 从指定阶段 checkpoint 恢复（文件已存在时）
bash "$exp/train_duo.sh" --resume "output/${exp}_DUO/best_stg2.pth"
bash "$exp/train_utdac2020.sh" --resume "output/${exp}_UTDAC2020/best_stg2.pth"

# 全量验证/测试（训练完成后；也可传入已存在的 best_stg1.pth）
bash "$exp/train_duo.sh" --test-only "output/${exp}_DUO/best_stg2.pth"
bash "$exp/train_utdac2020.sh" --test-only "output/${exp}_UTDAC2020/best_stg2.pth"
```

权重目录为 `output/D_FINE_N_UIE_Ours_Baseline_SAM_no_join_DUO` 与 `output/D_FINE_N_UIE_Ours_Baseline_SAM_no_join_UTDAC2020`。沿用 Baseline 保存策略，`last.pth` 仅在第一阶段定期更新，第二阶段可显式恢复已保存的 `best_stg2.pth`。两数据集使用各自的锁。已有正式输出或 TensorBoard 目录时，默认启动会退出。验证迭代和全量评估分别写入独立的 `*.verify.*` 和 `*.eval.*` 目录。单张 3090 上建议顺序运行两个数据集，以核查原版物理 batch 的显存用量。

## 文件变更

| 文件 | 职责 |
|---|---|
| `model.py` | 串接 SAM 预处理与原版检测输入，严格加载冻结权重 |
| `train.py` | Baseline Solver 适配、路径检查、训练及评估入口、恢复权重校验 |
| `verify.py` | 真实 batch 的检测损失、梯度、参数更新、SAM 状态、保存恢复及评估前向检查 |
| `dfine_hgnetv2_n_duo.yml`、`dfine_hgnetv2_n_utdac2020.yml` | 分别继承原版 Baseline 并覆盖本实验的数据和输出配置 |
| `train_duo.sh`、`train_utdac2020.sh`、`run.sh` | 指定服务器环境、入口、输出、文件锁和运行模式 |
| `README.md` | 操作说明与验收记录 |

变更均为新目录内新增文件。公共代码及原实验目录零改动。

## 验收记录

本机已执行 Python 编译检查和 GNU Bash 5.3 的三个脚本语法检查。配置检查使用项目的递归加载与合并函数，比较两套最终配置，覆盖历史路径迁移、模型和损失配置以及训练参数对齐。运行结果如下。

| 测试项目 | DUO | UTDAC2020 |
|---|---|---|
| 配置文件检查 | 通过 | 通过 |
| 模型构建 | 通过 | 通过 |
| Baseline 结构一致性 | 通过 | 通过 |
| SAM 权重加载 | 通过 | 通过 |
| 检测器权重加载 | 通过 | 通过 |
| 数据读取 | 通过 | 通过 |
| SAM 图像增强 | 通过 | 通过 |
| 检测器前向传播 | 通过 | 通过 |
| 检测损失计算 | 通过 | 通过 |
| 检测器梯度更新 | 未验证 | 通过 |
| SAM 参数冻结 | 未验证 | 通过 |
| 检测梯度隔离 | 未验证 | 通过 |
| 真实训练迭代 | 未验证 | 通过 |
| 验证与测试 | 未验证 | 未验证 |
| Checkpoint 保存和恢复 | 未验证 | 通过 |

服务器日志确认 UTDAC2020 的真实迭代验证通过。AMP 前四次跳过优化器更新，loss scale 从 65536 降至 4096，第 5 次实际更新了检测器。验证同时通过了 SAM 冻结与梯度隔离、checkpoint 保存重载和一个评估 batch 的前向与后处理。验证产物为 output/D_FINE_N_UIE_Ours_Baseline_SAM_no_join_UTDAC2020.verify.MiChgj/verify_step.pth。全量验证与测试仍待执行。

DUO 的服务器复跑日志确认数据、两套权重、图像增强和检测损失均已运行。AMP 前三次跳过更新，loss scale 从 65536 降至 8192。收到的日志截至第四次尝试的损失汇总，后续优化器状态、SAM 冻结和梯度隔离、checkpoint 保存与重载以及评估 batch 结果待核实。
