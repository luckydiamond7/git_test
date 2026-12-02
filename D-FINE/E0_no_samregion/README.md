# E0 / E1 增强内部消融

这是修订任务书的第一版代码实现。E0 为“全图统一调制”，E1 为“SAM 分区域调制、无区域损失”。共享实现放在 E0 目录，E1 提供独立配置与入口；两者均依赖只读的 `D_FINE_N_UIE_Ours_6`，部署时需要同时同步这些目录及原项目。

当前验收状态：本地 Python 语法检查、三项无深度学习依赖的协议测试已通过。当前本地运行时没有 torch/torchvision，也没有 DUO/UTDAC2020/LSUI 数据，因此服务器张量验证、四组训练迭代、完整训练和性能测量均**未验证／未测**。不能把生成的空结果表当作实验结果。

## 代码设计

| 文件 | 职责 |
|---|---|
| `components.py` | 原模型的无参数策略包装；E0 在真实 batch 尺寸生成全 1 标签；全局损失跳过 RegionLoss.forward |
| `data.py` | E0 使用原 CocoDetection 的 RGB/框变换与原 collate；LSUI 复现原 RGB 配对处理；E1 校验原尺寸、JSON RLE 与区域 PNG |
| `train_joint.py` | 共享完整初始化、参数/buffer 哈希、身份和恢复协议校验；复用原 N5 fit 与 joint engine |
| `protocol.py` | checkpoint 身份、文件哈希、源码清单 |
| `evaluate.py` | 三组统一 COCO、全参数、估计 FLOPs、包含后处理的 GPU 延迟 |
| `verify.py` | 区域策略、完整 N5 受控推理、RGB 一致性、损失数值、梯度探针及真实更新检查 |
| `summarize.py` | 两张首轮结果表、十项指标及观测差值；拒绝混合测量条件 |

不复制增强器或检测器。包装器只新增普通字符串属性，注册参数名保持 `enhancer.*`、`detector.*`。E0 和 E1 使用相同全局损失表达式。E1 的区域输入与是否计算区域损失完全分离。E0 无需区域缓存；它的预训练增强器仍可能接受过 SAM 监督，论文中必须披露。

当前实现固定单 GPU，默认 `gradient_accumulation_steps: 1`，使用原 Ours_6 每个物理 batch 更新一次的循环。可用 `-u gradient_accumulation_steps=4` 启用新累积循环，详见本文末尾。历史 E2 的更新协议仍需运行记录证明。检测 criterion、辅助监督和最佳权重规则沿用原实现。

## 原代码核查定位

以下为核查时的行号，均在项目根目录内：

| 位置 | 已确认的当前行为 |
|---|---|
| `D_FINE_N_UIE_Ours_6/train_duo.sh` | seed 0、AMP、共享 COCO 权重、LSUI batch 1、256 输入；历史根目录 `/root/sqwu/D-FINE` |
| `D_FINE_N_UIE_Ours_6/train_joint.py:39` | CLI/YAML 合并后构造共享增强器；拒绝累积步数不等于 1 |
| `D_FINE_N_UIE_Ours_6/components.py:114` | 增强器强制 FP32；检测及 LSUI 共用同一个 enhancer，检测前 clamp，无 detach |
| `D_FINE_N_UIE_Ours_6/sam_region_enhance_net.py:24` | scatter 按 batch 维隔离；空槽 sizes.clamp_min(1)，背景槽不被有效像素 gather |
| `D_FINE_N_UIE_Ours_6/sam_region_enhance_net.py:59` | 区域均值、标准差、描述 MLP、gather 调制；区域数量影响 MLP 工作量 |
| `D_FINE_N_UIE_Ours_6/region_data.py:42` | Mask 参与同步变换；sanitize 保护区域图；组批后最近邻缩放 |
| `D_FINE_N_UIE_Ours_6/enhancement_data.py:26` | 同名 LSUI 配对，原尺寸/RLE 核验，RGB 双线性、区域最近邻 |
| `D_FINE_N_UIE_Ours_6/uie_objective.py:18` | 区域系数为 region_weight × min(1,(epoch+1)/10) |
| `D_FINE_N_UIE_Ours_6/uie_objective.py:21` | 旧实现即使权重为零也调用区域损失，因此不能只改 CLI 系数 |
| `D_FINE_N_UIE_Ours_6/joint_engine.py:20` | detection + lambda_uie × UIE，一次联合 backward；日志包含各分量 |
| `D_FINE_N_UIE_Ours_6/joint_solver.py:22` | COCO 转移后再做训练图像数据驱动子空间初始化 |
| `D_FINE_N_UIE_Ours_6/detector_n5/initialization.py:9` | 固定采样种子、fit/check 图像、CUDA 参考网络、协方差/SVD 初始化 |
| `src/solver/_solver.py:115` | tuning 在 EMA/优化器构建前执行，故在此钩子加载共享完整状态 |
| `D_FINE_N_UIE_Ours_6/joint_solver.py:92` | AP50:95 选 best_stg1/best_stg2，90 epoch 后阶段切换 |
| `D_FINE_N_UIE_Ours_6/det_engine.py:144` | 串联模型前向及项目 COCO evaluator，使用原图 orig_size 后处理 |
| `D_FINE_N_UIE_Ours_6/profile_model.py:19` | calflops 原生值加经验补项，不能宣称精确 FLOPs |
| `tools/benchmark_latency.py:23` | 原测速后处理为可选项；新入口固定计入，不混用历史速度 |

以上不能证明历史 E2 的训练设置。先补齐 checkpoint、配置快照、代码版本、命令、日志、种子、物理 batch、初始化与完整数据证据，再决定是否可严格比较。

## 服务器准备及共享初始化

以下命令均在服务器执行；先完成原项目依赖安装及 VGG19-BN 权重缓存。Python 与服务器根路径按任务书设置。继承 YAML 中的旧根路径会在入口递归映射到实际项目根；最终配置写入 `run_protocol.json`。新配置的输出相对项目根，shell 入口首先 cd 到根目录。

```bash
cd /T2007001/lyp/Mymodel/D-FINE
PY=/T2007001/lyp/conda_envs/dfine_py310/bin/python
mkdir -p output/ablation_initial reports

# 每个数据集、每个种子只准备一次，E0/E1 使用同一文件。
for ds in DUO UTDAC2020; do
  "$PY" E0_no_samregion/train_joint.py --dataset "$ds" --seed 0 \
    --prepare-initial-state "output/ablation_initial/${ds}_seed0.pth"
done
```

初始文件在 COCO 加载、随机初始化和数据驱动初始化后保存，包含全模型参数/buffer、逐张量内容总哈希、原始权重哈希、选中初始化图像及哈希、源码哈希和 RNG 状态。加载后在首次优化步前再次核对完整模型哈希，并保存 `initial_model.pth`。源码变化会拒绝继续使用该初始文件；应先完成代码验收，再为正式四组准备新初始文件。该文件不是 E2 联合训练的最佳 checkpoint。

## 四个训练任务

```bash
bash E0_no_samregion/train_duo.sh --initial-state output/ablation_initial/DUO_seed0.pth
bash E0_no_samregion/train_utdac2020.sh --initial-state output/ablation_initial/UTDAC2020_seed0.pth
bash E1_samregion_no_regionloss/train_duo.sh --initial-state output/ablation_initial/DUO_seed0.pth
bash E1_samregion_no_regionloss/train_utdac2020.sh --initial-state output/ablation_initial/UTDAC2020_seed0.pth
```

按 GPU 资源依次运行。脚本带 flock 和追加 console.log，checkpoint/预览输出在任务书规定的四个目录；TensorBoard 位于对应 logs 目录。

后台、实时日志和恢复示例（替换目录及数据集即可用于四组）：

```bash
nohup bash E0_no_samregion/train_duo.sh \
  --initial-state output/ablation_initial/DUO_seed0.pth \
  > reports/E0_DUO_launch.log 2>&1 &
tail -f logs/E0_no_samregion_DUO/console.log
bash E0_no_samregion/train_duo.sh --resume output/E0_no_samregion_DUO/last.pth
```

恢复时不传 `--initial-state`。恢复会校验实验、数据集、seed、训练配置、损失设置及源码版本；评估同样拒绝 E0/E1 互换。RNG 在 epoch 边界恢复；原 DataLoader worker 状态没有逐 worker 序列化，不声称中途恢复与未中断训练逐位相同。

## 服务器验收顺序

```bash
"$PY" E0_no_samregion/verify.py --device cuda --loss --output reports/core_loss.json
for ds in DUO UTDAC2020; do
  "$PY" E0_no_samregion/verify.py --device cuda --real-data --loss --dataset "$ds" \
    --initial-state "output/ablation_initial/${ds}_seed0.pth" \
    --output "reports/alignment_${ds}.json"
done

# 四组各一个真实训练步；独立 smoke 目录，不能作为正式训练结果。
for dir in E0_no_samregion E1_samregion_no_regionloss; do
  for ds in DUO UTDAC2020; do
    "$PY" "$dir/train_joint.py" --dataset "$ds" --use-amp --seed 0 \
      --initial-state "output/ablation_initial/${ds}_seed0.pth" \
      --output-dir "output/smoke_${dir}_${ds}" --summary-dir "logs/smoke_${dir}_${ds}/tensorboard" \
      --max-train-steps 1 --max-val-steps 1 --preview-count 0 -u epochs=1
    "$PY" E0_no_samregion/verify.py --device cuda \
      --initial-model "output/smoke_${dir}_${ds}/initial_model.pth" \
      --checkpoint "output/smoke_${dir}_${ds}/last.pth" \
      --output "reports/update_${dir}_${ds}.json"
  done
done
```

`verify.py` 默认是实际增强器+小检测探针的内核检查；`--real-data` 才执行完整 N5 的同权重推理等价性和受控 RGB/框/LSUI 一致性。`--loss` 使用真实全局与区域损失，检查预热前后、FP32 与 CUDA autocast 的差值公式和零区域调用次数。真正的检测 criterion 梯度及联合更新由四组 smoke 训练及更新检查验收。smoke 验证只有一批，不能用其 AP 作为完整数据集结果。

## 六组统一评估

先按 `e2_evidence.template.json` 为每个数据集建立历史权重映射。必须填真实 SHA256 和数据集；未知训练协议字段保留待核实，不能由当前源码补写为已确认。当前评估工具保守标记参考资格，严格比较资格需独立完成审计。

```bash
# 六个组合的完整测试；默认 EMA、FP32、eval 未融合、BS=1、640x640。
for ds in DUO UTDAC2020; do
  for exp in E0 E1 E2; do
    case "$exp" in
      E0) dir=E0_no_samregion ;;
      E1) dir=E1_samregion_no_regionloss ;;
      E2) dir=D_FINE_N_UIE_Ours_6 ;;
    esac
    extra=()
    if [ "$exp" = E2 ]; then extra=(--e2-evidence "reports/E2_${ds}_evidence.json"); fi
    "$PY" E0_no_samregion/evaluate.py --experiment "$exp" --dataset "$ds" \
      --checkpoint "output/${dir}_${ds}/best_stg2.pth" "${extra[@]}" \
      --output "reports/${exp}_${ds}_all.json"
  done
done

# 单项测试：mode 可替换为 accuracy / params / flops / speed。
"$PY" E0_no_samregion/evaluate.py --experiment E0 --dataset DUO \
  --checkpoint output/E0_no_samregion_DUO/best_stg2.pth --mode speed \
  --output reports/E0_DUO_speed.json

"$PY" E0_no_samregion/summarize.py reports/*_all.json --output reports/tables.txt
```

历史权重不在默认路径时替换 `--checkpoint`。显式 `--weights model` 可测普通权重，但六组必须一致。缺少 EMA 时默认报错，不静默切换。默认采样为验证集前 16 个 COCO ID；也可通过 `--sample-ids ids.json` 固定清单，报告保存顺序、区域槽数与有效区域数。测速限 RTX 3090，预热 50 次、正式 300 次，FPS=1000/平均延迟，输入与区域图预载到 GPU；E0 forward 再生成单区域标签的真实开销保留。禁止同时运行其他 GPU 任务。

FLOPs 复用 Ours_6 的 calflops+经验补项，保存原生 FLOPs、MACs 和补项，不包含检测后处理；Top-K 等非乘加算子的计数不能视为精确覆盖。表头明确标为估计值，工具不可用或无法解释时记录 N/A 和原因。没有测量记录使用“未测”。

首轮汇总只接受每个组合一份完整报告，拒绝把不同种子或重复报告悄悄平均。至少三个配对种子的扩展需要另行增加逐种子和配对汇总；本版不自动安排 E2 重训，不宣称单次提升稳定或显著。

## 可选：物理 batch 8，累积 4 次

新增 `solver.py`、`joint_engine.py`、`accumulation.py`，E0/E1 共享；E2 不修改。四个 YAML 默认仍为 1。启用方法为在训练命令末尾增加 `-u gradient_accumulation_steps=4`。无需把物理 batch 改为 32。

每个累积窗口反传平均联合目标，增强器与检测器共同更新。每个物理检测 batch 仍搭配一个 LSUI batch（默认 1 张），因此完整窗口为 32 张检测图与 4 张 LSUI 输入。最后不足 4 个 batch 的窗口按实际 batch 数归一化并更新。不同物理 batch 大小的情况采用逐 batch 等权平均；不是按图像数加权。833 个 batch 对应 209 次更新尝试，最后一次只有一个物理 batch。

梯度裁剪在窗口结束、AMP unscale 后执行；EMA 与预热只在优化器未因 AMP 溢出跳过时更新。warmup_duration 仍按优化器更新次数计：默认 500 次对应约 2000 个物理 batch，而非 500 个物理 batch。学习率及 EMA 参数不自动放大或重标定。BatchNorm 和逐 batch 匹配保持原行为，所以 8×4 不严格等价于物理 batch 32。

本更新改变了源码哈希。不要覆盖正在运行的旧任务代码，也不要将已有 acc1 训练中途切换为 acc4；在独立项目副本中运行或等旧任务结束后同步更新。旧初始状态会被现有源码校验拒绝，应保留它，为这一版单独生成新完整初始文件。E0/E1 的新实验必须共享新文件，使用新输出目录：

```bash
cd /T2007001/lyp/Mymodel/D-FINE
PY=/T2007001/lyp/conda_envs/dfine_py310/bin/python
"$PY" E0_no_samregion/train_joint.py --dataset DUO --seed 0 \
  --output-dir output/E0_no_samregion_DUO_acc4 \
  --prepare-initial-state output/ablation_initial/DUO_seed0_acc4.pth \
  -u gradient_accumulation_steps=4

bash E0_no_samregion/train_duo.sh \
  --initial-state output/ablation_initial/DUO_seed0_acc4.pth \
  --output-dir output/E0_no_samregion_DUO_acc4 \
  --summary-dir logs/E0_no_samregion_DUO_acc4/tensorboard \
  -u gradient_accumulation_steps=4

bash E1_samregion_no_regionloss/train_duo.sh \
  --initial-state output/ablation_initial/DUO_seed0_acc4.pth \
  --output-dir output/E1_samregion_no_regionloss_DUO_acc4 \
  --summary-dir logs/E1_samregion_no_regionloss_DUO_acc4/tensorboard \
  -u gradient_accumulation_steps=4
```

shell 的 console.log 与锁文件仍沿用原 RUN 名称；新 checkpoint、metrics.jsonl 与 TensorBoard 使用上述 acc4 路径。运行前可执行 `python -m unittest discover -s E0_no_samregion -p test_accumulation.py -v`：包含末尾窗口、截断窗口，以及真实 torch 参数与大 batch 参考梯度更新比较。没有 torch 时后者明确跳过；本地未执行 CUDA AMP 或真实训练验收。

累积步数写入 checkpoint，恢复时不允许不同步数混用。若 E2 使用 acc1，新 acc4 的 E0/E1 与它存在训练协议差异，不能作为严格单变量消融比较。
