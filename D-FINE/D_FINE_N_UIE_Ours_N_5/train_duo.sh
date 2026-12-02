#!/usr/bin/env bash
set -euo pipefail
cd /root/sqwu/D-FINE
ulimit -n 65535
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
mkdir -p logs output/D_FINE_N_UIE_Ours_N_5_DUO
exec 9>logs/D_FINE_N_UIE_Ours_N_5_DUO.lock
flock -n 9 || { echo 'N_5 DUO training is already running.' >&2; exit 1; }
if [ -f output/D_FINE_N_UIE_Ours_N_5_DUO/last.pth ]; then
 echo 'DUO last.pth already exists; use the documented resume command.' >&2
 exit 1
fi
echo $$ >logs/D_FINE_N_UIE_Ours_N_5_DUO.pid
exec python -u D_FINE_N_UIE_Ours_N_5/train.py \
 -c D_FINE_N_UIE_Ours_N_5/config_duo.yml \
 -t weights/dfine_n_coco.pth --use-amp --seed 0
