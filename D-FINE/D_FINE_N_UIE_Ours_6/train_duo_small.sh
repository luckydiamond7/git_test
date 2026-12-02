#!/usr/bin/env bash
set -euo pipefail
cd /root/sqwu/D-FINE
ulimit -n 65535
mkdir -p logs output/D_FINE_N_UIE_Ours_6_DUO_small
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
python D_FINE_N_UIE_Ours_6/train_joint.py \
 -c D_FINE_N_UIE_Ours_6/dfine_hgnetv2_n_duo_small.yml \
 --use-amp --seed 0 -t weights/dfine_n_coco.pth \
 --uie-pretrained-checkpoint /root/sqwu/D-FINE/UIE_Net2/outputs/SAMRegionEnhanceNet/best_psnr.pth \
 --output-dir output/D_FINE_N_UIE_Ours_6_DUO_small \
 --uie-train-input /root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/input \
 --uie-train-target /root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/target \
 --uie-train-regions /root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/input-regions \
 --uie-resize 256 --uie-batch-size 1 --uie-num-workers 2 \
 --uie-loss-weight 1.0 --uie-lr 5e-5 --uie-weight-decay 0.0 \
 --uie-region-weight 0.2 --uie-vgg-weight 1.0 \
 --save-enhanced-every 500 --preview-count 4 \
 -u train_dataloader.total_batch_size=8 val_dataloader.total_batch_size=16
