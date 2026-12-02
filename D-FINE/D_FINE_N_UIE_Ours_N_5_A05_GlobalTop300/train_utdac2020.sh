#!/usr/bin/env bash
set -euo pipefail
cd /T2007001/lyp/Mymodel/D-FINE
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
folder=D_FINE_N_UIE_Ours_N_5_A05_GlobalTop300
name=D_FINE_N_UIE_Ours_N_5_A05_GlobalTop300_UTDAC2020
out="output/$name"
python=/T2007001/lyp/conda_envs/dfine_py310/bin/python
mkdir -p logs output
exec 9>"logs/$name.lock"
flock -n 9 || { echo "Already running: $name" >&2; exit 1; }
args=()
case "${1:-train}" in
  train) [[ $# == 0 && ! -e "$out" && ! -e "logs/$name" ]] || { echo "Existing experiment or invalid arguments" >&2; exit 1; } ;;
  --resume) [[ $# == 1 && -f "$out/last.pth" ]] || { echo "Missing last.pth or invalid arguments" >&2; exit 1; }; args=(--resume "$out/last.pth") ;;
  --verify) [[ $# == 1 ]]; args=(--verify-dir "$(mktemp -d "$out.verify.XXXXXX")") ;;
  *) echo "Use no arguments, --verify or --resume" >&2; exit 2 ;;
esac
exec "$python" -m "$folder.train" "$folder/config_utdac2020.yml" "${args[@]}"
