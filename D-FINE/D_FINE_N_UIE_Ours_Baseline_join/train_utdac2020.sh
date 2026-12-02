#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ulimit -n 65535
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
experiment=D_FINE_N_UIE_Ours_Baseline_join_UTDAC2020
folder=D_FINE_N_UIE_Ours_Baseline_join
config="$folder/dfine_hgnetv2_n_utdac2020.yml"
out="output/$experiment"
summary="logs/$experiment/tensorboard"
mkdir -p logs
exec 9>"logs/$experiment.lock"
flock -n 9 || { echo "$experiment is already running." >&2; exit 1; }
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != "--resume" ]; }; then
  echo "Usage: bash $folder/train_utdac2020.sh [--resume]" >&2
  exit 2
fi
init=(-t weights/dfine_n_coco.pth)
preflight=()
if [ "$#" -eq 1 ]; then
  [ -f "$out/last.pth" ] || { echo "Missing resume checkpoint: $out/last.pth" >&2; exit 1; }
  init=(-r "$out/last.pth")
  preflight=(--resume "$out/last.pth")
else
  for directory in "$out" "$summary"; do
    if [ -d "$directory" ] && [ -n "$(find "$directory" -mindepth 1 -print -quit)" ]; then
      echo "Existing experiment: $directory; use --resume or a new experiment directory." >&2
      exit 1
    fi
  done
fi
command -v python >/dev/null || { echo 'Python is not available.' >&2; exit 1; }
python "$folder/preflight.py" -c "$config" "${preflight[@]}"
mkdir -p "$out"
pid_file="logs/$experiment.pid"
echo $$ >"$pid_file"
trap 'status=$?; rm -f "$pid_file"; if [ "$status" -ne 0 ]; then echo "Training failed with exit code $status" >&2; fi; exit "$status"' EXIT
python -u "$folder/train_joint.py" \
 -c "$config" "${init[@]}" --use-amp --seed 0 \
 --output-dir "$out" --summary-dir "$summary" \
 --uie-pretrained-checkpoint /root/sqwu/D-FINE/UIE_Net2/outputs/SAMRegionEnhanceNet/best_psnr.pth \
 --uie-train-input /root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/input \
 --uie-train-target /root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/target \
 --uie-train-regions /root/sqwu/D-FINE/UIE_Net2/data/LSUI/train/input-regions \
 --uie-resize 256 --uie-batch-size 1 --uie-num-workers 2 \
 --uie-loss-weight 1.0 --uie-lr 5e-5 --uie-weight-decay 0.0 \
 --uie-region-weight 0.2 --uie-vgg-weight 1.0 \
 --save-enhanced-every 500 --preview-count 4
