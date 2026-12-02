# Baseline_join 代码审查、修改与验证报告

日期：2026-11-16。范围：仅 D_FINE_N_UIE_Ours_Baseline_join；未修改 src、全局 configs、Ours_6、其他实验、数据或已有权重。

## 结论与验收边界

代码层面保持原版 D-FINE-N 检测器及 DFINECriterion，SAM 网络和增强损失与 Ours_6 源码逐字比较一致（忽略 BOM/换行/首尾空白）。联合前向没有在增强器与检测器之间截断计算图。
本次修复训练、恢复、配置隔离及测试入口问题，并提供服务器真实双数据集验证脚本。
但不宣称“两组训练已通过”：本机没有 PyTorch/PyYAML、没有这些服务器数据，也没有服务器连接能力。用户已确认训练仅在服务器进行，大文件不存放本地是预期情况。服务器文件存在性及至少一次真实训练迭代仍待验证，因此严格验收条件尚未全部满足。
原始本机执行证据见 validation/local_audit.json。这里的“未验证”不代表检测到模型训练失败。

## 一、原有文件结构与逐文件作用

审查前目录含 22 个文件：14 个 Python、4 个 YAML、3 个 shell、README.md，__init__.py 已计入 Python 数量。具体按下表列举（以文件清单为准）。

| 文件 | 实际作用及核查结果 |
|---|---|
| __init__.py | 包入口；不注册 N_5 检测器。全局 src/__init__.py 加载 data/nn/optim/zoo 注册原版模型 |
| baseline_join.yml | 继承 configs/dfine/underwater/dfine_hgnetv2_n_duo.yml；仅切换 SAM-aware Dataset/Collate、物理 batch 更新策略 |
| dfine_hgnetv2_n_duo.yml | DUO 数据/区域/日志/输出、batch 8/16、100 epoch |
| dfine_hgnetv2_n_utdac2020.yml | 继承 DUO 训练策略，完整覆盖 UTDAC2020 train/test 图像、标注及区域目录 |
| dfine_hgnetv2_n_duo_small.yml | 可选 DUO-small 配置 |
| train_joint.py | 命令行、COCO/SAM 初始化、构造原版检测器并包裹 JointUIEDetector、添加增强器参数组 |
| components.py | strict SAM 权重加载、配对 loader、增强损失构建、可微串行模型与预览 |
| sam_region_enhance_net.py | SAMRegionEnhanceNet：U 形 RGB 特征、区域统计池化和区域条件调制；非 SAM 分割模型本体 |
| global_losses.py | 全局 MSE、VGG19-BN 特征 L1、SSIM；VGG 参数冻结，仅作为损失网络 |
| sam_region_losses.py | 区域均等权 MSE/掩膜归一化 SSIM；排除区域背景，背景由全局损失监督 |
| uie_objective.py | 汇总增强损失；区域权重前 10 epoch 渐进启用；VGG 始终 eval |
| enhancement_data.py | LSUI 同名 input/target 配对，尺寸、JSON/RLE/mask 对齐，RGB /255、mask 最近邻缩放 |
| region_data.py | SAM mask 跟随图像几何变换，包装 SanitizeBoundingBoxes 避免按检测实例过滤 SAM 区域；collate 同步缩放 |
| joint_engine.py | 每步检测 batch + 独立 LSUI batch，共享增强器，总损失反传和单次 AdamW 更新 |
| base_joint_solver.py | 原版 BaseSolver 生命周期接口、LSUI loader、训练/验证/最佳权重与增强器导出 |
| joint_solver.py | Baseline COCO 迁移、断点架构/检测设置核验 |
| det_engine.py | 实际使用 evaluate；保留的 train_one_epoch 不在联合训练调用链中 |
| smoke_test.py | 合成数据结构、检测梯度和增强器更新检查；原尺寸过小，已修复 |
| train_duo.sh / train_utdac2020.sh / train_duo_small.sh | 训练启动包装，已完善锁、续训、防覆盖、路径预检及异常退出 |
| README.md | 使用说明，本次重写与最终行为一致 |

发现并修复的问题：

1. smoke_test 原先 128×128 经 stride16/32 只有 80 个特征位置，低于原版 300 queries；改为 320×320（500 个位置），不改检测器。
2. 全局 yaml_utils.load_config 的 cfg=dict() 默认对象可跨配置残留；新增本地 JointYAMLConfig，显式传入新字典，不修改全局函数。
3. AMP overflow 时原循环仍更新 EMA/warmup；现仅在优化器真实执行更新后推进，并记录 optimizer_updates。
4. 非有限 loss 原本在 optimizer.step 之后才报错；现 backward 前即拒绝非有限联合 loss。
5. 原 optimizer 核查只数增强器参数量；现核查全部可训练参数的 identity，要求无遗漏、无重复。
6. 原 COCO 迁移只做宽松形状匹配；现拒绝非分类头的意外缺失/形状变化，允许旧官方权重缺省的确定性 num_points_scale buffer。分类头保持当前数据集初始化；不切片、不改检测结构。
7. 原 resume 没有校验完整增强损失系数和更新策略；现保存并检查损失、SAM 架构、检测设置、更新策略，并显式使用 weights_only=False 读取可信训练断点。
8. 原 resume/test 仍强依赖原 SAM 预训练文件；现由联合断点的 sam_uie_config 建网络，再加载完整联合权重。
9. 原 last.pth 在验证前保存，最佳指标可能滞后；现在验证后再次保存最新指标。阶段切换加载 best 后，last_epoch 显式写成当前 epoch，避免继承旧 epoch 导致错位。
10. 原启动脚本只保护 last.pth；现保护非空输出/summary，支持 --resume、PID 和 flock、失败退出提示，并在模型启动前预检真实文件。
11. 原测试仅覆盖检测梯度；新增真实 LSUI 增强梯度隔离、完整联合更新、预测对齐、验证及断点往返检查。
12. 固定本实验外层 uie_loss_weight=1，防止误设为零使实验偏离 Detection Loss + Enhancement Loss。保留增强损失内部原有组成权重。

## 二、detector_n5 专项结论

Ours_6 的 __init__.py 导入 detector_n5.model/criterion；其 dfine_n_n5_duo.yml 把 DFINE 三组件替换成 Ours6N5Backbone/Ours6N5Encoder/Ours6N5Decoder，把 criterion 替换成 Ours6N5Criterion。joint_solver.py 调用其权重迁移和数据感知子空间初始化。因此它是 Ours_6 的必要检测实现，不是通用 SAM 依赖。

| detector_n5 文件 | 实际功能 | Baseline_join 需要？ |
|---|---|---|
| __init__.py | 注册自定义模型入口 | 否 |
| model.py | 低秩 HGNetv2、P2/P3 高频桥、多尺度输出、细粒度 shortlist/query 分配 | 否 |
| low_rank.py | LowRankPointwise、BN 加权 SVD 分解 | 否 |
| initialization.py | 使用原 COCO 参考网络及训练图像协方差做数据感知子空间初始化 | 否 |
| weight_transfer.py | 为 N_5 的低秩、额外尺度、采样槽做 COCO 权重适配 | 否 |
| caf.py | CAF/CAF_Down 特征融合 | 否 |
| dysample.py | 可学习偏移的动态上采样 | 否 |
| scale_selection.py | 空间尺度注意力选择 | 否 |
| criterion.py | MAL 混合、形状/内框 IoU、NWD 混合、fine objectness 监督 | 否 |

Baseline_join 的配置链：dfine_hgnetv2_n_duo.yml → baseline_join.yml → configs/dfine/underwater/dfine_hgnetv2_n_duo.yml → 全局 include。
实际调用 src/zoo/dfine/dfine.py:DFINE.forward → src/nn/backbone/hgnetv2.py:HGNetv2 → src/zoo/dfine/hybrid_encoder.py:HybridEncoder → src/zoo/dfine/dfine_decoder.py:DFINETransformer；检测损失 src/zoo/dfine/dfine_criterion.py:DFINECriterion。
没有导入 detector_n5。未补充该文件夹，避免改变消融实验结构。
Ours_6 的 profile_model.py 也导入 N_5 专用模块，因此没有直接复制为本组的训练强制依赖。

## 三、实验逻辑与梯度路径

检测支路：检测 RGB [B,3,640,640]，float32，/255 得到 [0,1]；SAM 整数区域 [B,640,640] 随图像的几何变换同步。增强器内部为 4 的倍数做 replicate pad，输出裁回原尺寸。检测输入 clamp 到 [0,1]，再传原版 DFINE，targets 原样进入解码器和 criterion。
增强监督支路：独立 LSUI input/target 同名配对，同时缩放为 256×256，使用 input 对应区域。两条支路共享同一个 enhancer，而非两套网络。

L_UIE = MSE + (1-SSIM) + 1.0×VGG_feature_L1 + [0.2×min(1,(epoch+1)/10)]×RegionLoss。
L_total = L_detection + L_UIE。
每个检测 batch 配一个 LSUI batch；LSUI loader 耗尽后循环。不能把独立 LSUI 的 target 用作检测图像目标，本实现没有这样配错图。

enhance() 仅关闭 autocast、保持 FP32 scatter 运算，不关闭 autograd。SAM 输出到 detector 之间没有 detach/no_grad。
_save_preview 中的 detach 只作用于存图的局部副本，不替换 forward 返回的增强图。
clamp 在越界像素处有局部饱和梯度，这是 Ours_6 原有做法；是否产生非零有效参数梯度仍必须以真实梯度测试为准，不能仅靠代码推断。
原版 DFINE 内部 proposal/参考点/匹配目标有设计内的 detach/no_grad，保留原样；cross-attention 的 memory 特征仍可把监督传回 backbone 和 enhancer。
VGG 损失网络冻结，与 SAM 冻结无关；enhancer.requires_grad_(True) 显式启用，检测 backbone freeze_at=-1、freeze_norm=False。

一个 AdamW 管理所有模型参数，增强器单独参数组 lr=5e-5、weight_decay=0；检测器继承原版 backbone lr=1e-4、其余默认 lr=2e-4 和 norm/bias 衰减规则。初始化权重不意味着冻结参数。
训练仍按 Ours_6 每物理 batch 更新一次；本仓库 D_FINE_N_Baseline 使用 accumulation=4，新组使用 1。结构和检测损失相同，但训练有效 batch 不同，论文对照必须披露或另外统一全部对照组的训练协议，本次不擅自修改其他实验。
默认 use_ema=False（继承 runtime）；若显式开启 EMA，更新节奏已修复。
VGG 仍沿用 Ours_6 的输入处理和预训练 VGG19-BN；首次使用需服务器有 torchvision 对应权重缓存或下载能力，不会偷偷用随机 VGG 代替。

## 四、服务器路径核对

以下均为已有代码中的真实引用，不是本次编造的占位路径。已核对 Ours_6/train_duo.sh、train_joint.py、dfine_hgnetv2_n_duo.yml、dfine_hgnetv2_n_utdac2020.yml、UTDAC2020训练与测试说明.txt，以及 Baseline 的 UTDAC 配置、no_join 对应配置。

| 用途 | 路径 |
|---|---|
| 项目根目录 | /root/sqwu/D-FINE |
| COCO 检测初始化 | /root/sqwu/D-FINE/weights/dfine_n_coco.pth |
| SAM 增强初始化 | /root/sqwu/D-FINE/UIE_Net2/outputs/SAMRegionEnhanceNet/best_psnr.pth |
| LSUI 输入/目标/区域 | /root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/input；target；input-regions |
| DUO 训练/验证图像 | /root/sqwu/D-FINE/data/DUO/images/train；val |
| DUO 区域 | /root/sqwu/D-FINE/data/DUO/images/train-regions；val-regions |
| DUO 标注 | /root/sqwu/D-FINE/data/DUO/annotations/instances_train_zero_based.json；instances_val_zero_based.json |
| UTDAC 训练/验证图像 | /root/sqwu/D-FINE/data/UTDAC2020/images/train；test |
| UTDAC 区域 | /root/sqwu/D-FINE/data/UTDAC2020/images/train-regions；test-regions |
| UTDAC 标注 | /root/sqwu/D-FINE/data/UTDAC2020/annotations/instances_train2017_zero_based.json；instances_val2017_zero_based.json |

preflight.py 在服务器检查完整路径、COCO category 0..3、所有检测图像尺寸及 SAM mask 元数据，并复用原 RegionDataset 检查全部 LSUI 配对/RLE/尺寸；发现问题直接报错，不生成替代数据。文件在本机不存在不构成路径配置错误；服务器实际存在性待预检确认。
Ours_6 的 UTDAC 启动命令实际放在说明 txt 中；未假定存在它没有的 train_utdac2020.sh。no_join 的该脚本还残留 no_join_1 路径，本组未沿用此错误，而从 Ours_6 的正确入口和 UTDAC 配置生成。

## 五、修改记录

| 类型 | 文件 | 目的 |
|---|---|---|
| 新增 | config.py | 新字典加载配置，避免跨数据集残留；保持 YAMLConfig 原接口 |
| 新增 | preflight.py | 服务器完整路径及真实数据对齐预检 |
| 新增 | verify_training.py | 真实样本原版预测对齐、两类梯度来源隔离、联合更新、验证、断点往返 |
| 新增 | verify_dual_dataset.sh | 双数据集 FP32/AMP、真实 fit/test 统一验证入口，独立时间戳结果目录 |
| 新增 | validation/local_audit.json | 本机静态检查和实际启动错误证据 |
| 新增 | AUDIT_REPORT.md | 本报告 |
| 修改 | train_joint.py | 配置隔离、原版组件约束、SAM 可训练、resume 无需初始 SAM 权重、严格损失系数、防覆盖、清理分布式 |
| 修改 | joint_solver.py | COCO 完整迁移约束、断点策略/损失/SAM 校验、可信断点加载 |
| 修改 | base_joint_solver.py | optimizer 完整覆盖检查、空 loader 检查、epoch 和最新指标持久化 |
| 修改 | joint_engine.py | loss 有限性提前检查、AMP 跳步同步、更新指标 |
| 修改 | smoke_test.py | 使用隔离配置加载和合法输入尺寸 |
| 修改 | train_duo.sh、train_utdac2020.sh、train_duo_small.sh | 自动定位项目根目录、预检、防重复/覆盖、--resume、进程记录与异常提示 |
| 修改 | README.md | 最终运行和验证说明 |
| 未改 | SAM 网络、增强损失和 paired dataset 的五个实现文件 | 与 Ours_6 文本等价检查通过 |
| 删除 | 无 | 没有删除实验文件 |

## 六、服务器验证步骤

在 /root/sqwu/D-FINE 中执行：

```bash
bash D_FINE_N_UIE_Ours_Baseline_join/verify_dual_dataset.sh
```

该脚本依次运行：4 个 Bash 脚本 bash -n；合成梯度测试；两组真实数据预检；每组 FP32/AMP 梯度来源隔离及一次联合更新；每组实际 fit 一步并保存 last/best；加载 last.pth 做 test。结果放入本实验 validation/server_时间戳_PID，日志含退出原因，成功时生成各组 verification.json。
任何步骤失败，整体验证退出；不得把仅构建成功当作训练通过。
本脚本把验证 batch 降至 2 以降低显存；正式默认训练 batch=8，完整 100 epoch 和 batch8 峰值显存仍需实际训练确认。

## 七、训练、日志、进程与断点命令

下面命令均在 /root/sqwu/D-FINE 执行。nohup 使用追加重定向 >>，避免截断已有日志。脚本防重复使用每实验独立 flock，记录的是启动 shell PID，python 是它的子进程。新训拒绝非空输出与 TensorBoard 目录；续训明确指定 --resume。

### DUO

前台：
```bash
bash D_FINE_N_UIE_Ours_Baseline_join/train_duo.sh
```
后台：
```bash
mkdir -p logs
nohup bash D_FINE_N_UIE_Ours_Baseline_join/train_duo.sh >> logs/D_FINE_N_UIE_Ours_Baseline_join_DUO.log 2>&1 < /dev/null &
```
实时日志：
```bash
tail -f logs/D_FINE_N_UIE_Ours_Baseline_join_DUO.log
```
进程：
```bash
ps -p "$(cat logs/D_FINE_N_UIE_Ours_Baseline_join_DUO.pid)" -o pid,ppid,stat,etime,args
pgrep -a -P "$(cat logs/D_FINE_N_UIE_Ours_Baseline_join_DUO.pid)"
```
后台恢复：
```bash
nohup bash D_FINE_N_UIE_Ours_Baseline_join/train_duo.sh --resume >> logs/D_FINE_N_UIE_Ours_Baseline_join_DUO.log 2>&1 < /dev/null &
```
权重目录：/root/sqwu/D-FINE/output/D_FINE_N_UIE_Ours_Baseline_join_DUO/。

### UTDAC2020

前台：
```bash
bash D_FINE_N_UIE_Ours_Baseline_join/train_utdac2020.sh
```
后台：
```bash
mkdir -p logs
nohup bash D_FINE_N_UIE_Ours_Baseline_join/train_utdac2020.sh >> logs/D_FINE_N_UIE_Ours_Baseline_join_UTDAC2020.log 2>&1 < /dev/null &
```
实时日志：
```bash
tail -f logs/D_FINE_N_UIE_Ours_Baseline_join_UTDAC2020.log
```
进程：
```bash
ps -p "$(cat logs/D_FINE_N_UIE_Ours_Baseline_join_UTDAC2020.pid)" -o pid,ppid,stat,etime,args
pgrep -a -P "$(cat logs/D_FINE_N_UIE_Ours_Baseline_join_UTDAC2020.pid)"
```
后台恢复：
```bash
nohup bash D_FINE_N_UIE_Ours_Baseline_join/train_utdac2020.sh --resume >> logs/D_FINE_N_UIE_Ours_Baseline_join_UTDAC2020.log 2>&1 < /dev/null &
```
权重目录：/root/sqwu/D-FINE/output/D_FINE_N_UIE_Ours_Baseline_join_UTDAC2020/。

两个目录均保存 last.pth、周期 checkpoint、best_stg1.pth/best_stg2.pth（对应阶段有验证提升后才出现），并导出 best_stg1_uie.pth/best_stg2_uie.pth。resume 使用 last.pth，包含原模型、optimizer、scheduler/warmup、scaler/EMA（若启用）、epoch 和最佳指标。原框架未保存数据 loader/RNG 精确位置，因此不承诺逐比特完全复现中断位置。

## 八、本机测试结果

已实际执行：17 个 Python 文件 ast.parse；本地导入目标文件存在性；4 条配置 include 路径；SAM 网络/损失/paired dataset 五文件源码等价；shell LF 与入口引用；COCO zip 与 pickle 元数据读取（未执行 pickle，未加载张量）；分别尝试运行 DUO/UTDAC verify_training、smoke_test 和 preflight。

本机 Python 3.12.14；GPU 为 RTX 4060 Laptop 8GB。torch、torchvision、PyYAML、scipy、tensorboard、faster_coco_eval 不在该 Python 环境，且无可用 Bash。曾尝试仅安装 PyYAML，包源未返回可用版本；未更改全局环境。之后按用户要求，以服务器验证为准。

| 测试项目 | DUO | UTDAC2020 |
|---|---|---|
| Python 语法与本地导入目标路径 | 通过（非执行导入） | 通过（非执行导入） |
| 配置文件检查 | 未验证：include 路径通过，PyYAML 格式/合并执行待服务器 | 未验证：include 路径通过，PyYAML 格式/合并执行待服务器 |
| Bash 语法 | 未验证：本机无 Bash；已检查 LF/入口 | 未验证：本机无 Bash；已检查 LF/入口 |
| 模型构建 | 未验证：缺 torch，启动退出1 | 未验证：缺 torch，启动退出1 |
| 预训练权重加载 | 未验证：COCO 文件存在且能读 zip 元数据；张量加载未执行 | 未验证：同左；SAM 文件仅位于服务器 |
| 数据加载 | 未验证：数据仅位于服务器 | 未验证：数据仅位于服务器 |
| 前向传播 | 未验证：环境阻塞 | 未验证：环境阻塞 |
| 联合损失计算 | 未验证：环境阻塞 | 未验证：环境阻塞 |
| 梯度回传 | 未验证：有源码路径依据，尚无实际梯度数值 | 未验证：同左 |
| 优化器更新 | 未验证：提供完整覆盖断言和实际计步验证 | 未验证：同左 |
| 训练迭代 | 未验证：尚未访问服务器 | 未验证：尚未访问服务器 |
| Checkpoint 保存与恢复 | 未验证：服务器验证脚本覆盖 | 未验证：服务器验证脚本覆盖 |

只有服务器 verify_dual_dataset.sh 全部执行通过并检查产物后，才能把上述动态项目改标为“通过”。当前交付完成的是审查、修复和可执行验证流程，未冒称完成双数据集真实训练验收。
