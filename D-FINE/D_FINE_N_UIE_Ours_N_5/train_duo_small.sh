#!/usr/bin/env bash
set -euo pipefail
cd /root/sqwu/D-FINE
ulimit -n 65535
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
mkdir -p logs output/D_FINE_N_UIE_Ours_N_5
exec 9>logs/D_FINE_N_UIE_Ours_N_5.lock
flock -n 9 || { echo "N5 is already running" >&2; exit 1; }
echo $$ >logs/D_FINE_N_UIE_Ours_N_5.pid
if [ -f output/D_FINE_N_UIE_Ours_N_5/last.pth ]; then
 echo '当前目录已有训练权重，请使用运行说明中的续训命令。' >&2
 exit 1
fi
exec python -u D_FINE_N_UIE_Ours_N_5/train.py \
 -c D_FINE_N_UIE_Ours_N_5/config.yml \
 -t weights/dfine_n_coco.pth --use-amp --seed 0
