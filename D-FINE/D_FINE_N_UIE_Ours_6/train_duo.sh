#!/usr/bin/env bash
set -euo pipefail
cd /root/sqwu/D-FINE
ulimit -n 65535
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
mkdir -p logs output/D_FINE_N_UIE_Ours_6_DUO
exec 9>logs/D_FINE_N_UIE_Ours_6_DUO.lock
flock -n 9 || { echo 'Ours_6 DUO training is already running.' >&2; exit 1; }
if [ -f output/D_FINE_N_UIE_Ours_6_DUO/last.pth ]; then
 echo 'DUO last.pth already exists; use the documented resume command.' >&2
 exit 1
fi
echo $$ >logs/D_FINE_N_UIE_Ours_6_DUO.pid
exec python -u D_FINE_N_UIE_Ours_6/train_joint.py \
 -c D_FINE_N_UIE_Ours_6/dfine_hgnetv2_n_duo.yml \
 --use-amp --seed 0 -t weights/dfine_n_coco.pth \
 --uie-pretrained-checkpoint /root/sqwu/D-FINE/UIE_Net2/outputs/SAMRegionEnhanceNet/best_psnr.pth \
 --uie-train-input /root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/input \
 --uie-train-target /root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/target \
 --uie-train-regions /root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/input-regions \
 --uie-resize 256 --uie-batch-size 1 --uie-num-workers 2 \
 --uie-loss-weight 1.0 --uie-lr 5e-5 --uie-weight-decay 0.0 \
 --uie-region-weight 0.2 --uie-vgg-weight 1.0 \
 --save-enhanced-every 500 --preview-count 4
