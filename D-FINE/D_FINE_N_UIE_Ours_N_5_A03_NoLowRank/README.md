# D_FINE_N_UIE_Ours_N_5_A03_NoLowRank

A03 将两处 HGBlock aggregation 内的四个低秩卷积及 P4、P5 投影恢复为密集 1×1。原来的 BN、激活、桥接、三尺度注意力及分配额查询继续使用。恢复的六个卷积从原版 COCO 权重逐张量加载，不执行低秩分解。

## 服务器运行

```bash
cd /T2007001/lyp/Mymodel/D-FINE
exp=D_FINE_N_UIE_Ours_N_5_A03_NoLowRank
py=/T2007001/lyp/conda_envs/dfine_py310/bin/python
mkdir -p logs
# 两个数据集分别验证，单卡串行运行
bash "$exp/train_duo.sh" --verify
bash "$exp/train_utdac2020.sh" --verify
# 前台训练：分别执行
bash "$exp/train_duo.sh"
bash "$exp/train_utdac2020.sh"
# 或后台训练：单卡每次启动一组
nohup bash "$exp/train_duo.sh" >> "logs/${exp}_DUO.log" 2>&1 < /dev/null &
nohup bash "$exp/train_utdac2020.sh" >> "logs/${exp}_UTDAC2020.log" 2>&1 < /dev/null &
tail -n 100 -f "logs/${exp}_DUO.log"
tail -n 100 -f "logs/${exp}_UTDAC2020.log"
pgrep -af "[p]ython.*$exp.train"
# 从本组正式输出内的 last.pth 继续
bash "$exp/train_duo.sh" --resume
bash "$exp/train_utdac2020.sh" --resume
# 全量评估与性能测试，使用各自验证 AP 最优的 best.pth
for ds in duo utdac2020; do
  "$py" -m D_FINE_N_UIE_Ours_N_5_A03_NoLowRank.evaluate_models a03 "$ds" "output/${exp}_${ds^^}/best.pth" --json "logs/${exp}_${ds^^}.results.json"
done
```

初始权重为项目根目录的 `weights/dfine_n_coco.pth`。输出为 `output/${exp}_DUO` 与 `output/${exp}_UTDAC2020`，独立验证使用随机后缀目录。恢复时校验数据集和模型身份。原版完整 N5 训练入口有针对该模型的参数预算门槛，消融训练直接复用 N5 solver 的训练循环，允许各结构按实测复杂度比较。

## 文件与依赖

| 本目录新增文件 | 用途 |
|---|---|
| model.py | 注册本组替换模块，其余模块由 N5 和公共 D-FINE 创建 |
| train.py | 受限 COCO 初始化、实验 checkpoint 标识和 N5 训练循环 |
| config_duo.yml、config_utdac2020.yml | 分别覆盖原 N5 两套配置的模型及绝对路径 |
| train_duo.sh、train_utdac2020.sh | 单卡入口、文件锁、输出保护、恢复及独立验证 |
| verify.py | 结构、真实 batch 前后向、累积更新、保存重载和单批评估 |
| evaluate_models.py、results.py、AUDIT.md | 五模型通用评估、结果汇总和双数据集审查报告 |
| README.md | 本组运行说明 |

本机已执行 Python 编译、递归 YAML 比对、Bash 语法检查。服务器动态验证待执行。三个实验均为纯检测器。
