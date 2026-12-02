#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
folder=D_FINE_N_UIE_Ours_Baseline_join
run="$folder/validation/server_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$run"
for script in train_duo.sh train_utdac2020.sh train_duo_small.sh verify_dual_dataset.sh; do
  bash -n "$folder/$script"
done
python "$folder/smoke_test.py" >"$run/synthetic.log" 2>&1
for dataset in duo utdac2020; do
  config="$folder/dfine_hgnetv2_n_$dataset.yml"
  python "$folder/preflight.py" -c "$config" >"$run/${dataset}_preflight.log" 2>&1
  for mode in fp32 amp; do
    amp=()
    if [ "$mode" = amp ]; then amp=(--use-amp); fi
    python "$folder/verify_training.py" -c "$config" -t weights/dfine_n_coco.pth \
      "${amp[@]}" --seed 0 --uie-num-workers 0 \
      --output-dir "$run/${dataset}_$mode" --summary-dir "$run/${dataset}_${mode}_tensorboard" \
      -u train_dataloader.total_batch_size=2 train_dataloader.num_workers=0 \
      val_dataloader.total_batch_size=2 val_dataloader.num_workers=0 \
      >"$run/${dataset}_$mode.log" 2>&1
  done
  # Exercise the actual fit loop as well: save last/best, run validation, then resume/test.
  python "$folder/train_joint.py" -c "$config" -t weights/dfine_n_coco.pth \
    --use-amp --seed 0 --uie-num-workers 0 --preview-count 0 \
    --max-train-steps 1 --max-val-steps 1 \
    --output-dir "$run/${dataset}_fit" --summary-dir "$run/${dataset}_fit_tensorboard" \
    -u epochs=1 train_dataloader.total_batch_size=2 train_dataloader.num_workers=0 \
    val_dataloader.total_batch_size=2 val_dataloader.num_workers=0 \
    >"$run/${dataset}_fit.log" 2>&1
  python "$folder/train_joint.py" -c "$config" -r "$run/${dataset}_fit/last.pth" \
    --test-only --max-val-steps 1 --preview-count 0 \
    --output-dir "$run/${dataset}_test" --summary-dir "$run/${dataset}_test_tensorboard" \
    -u val_dataloader.total_batch_size=2 val_dataloader.num_workers=0 \
    >"$run/${dataset}_test.log" 2>&1
done
echo "Dual-dataset verification passed; evidence: $run"
