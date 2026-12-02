#!/usr/bin/env bash
set -euo pipefail
ROOT=${DFINE_ROOT:-/T2007001/lyp/Mymodel/D-FINE}
PYTHON=${DFINE_PYTHON:-/T2007001/lyp/conda_envs/dfine_py310/bin/python}
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTHONUNBUFFERED=1
RUN=E1_samregion_no_regionloss_UTDAC2020
mkdir -p "logs/$RUN"
exec 9>"logs/$RUN/run.lock"
flock -n 9 || { echo "$RUN is already running" >&2; exit 1; }
"$PYTHON" -u E1_samregion_no_regionloss/train_joint.py --dataset UTDAC2020 --use-amp --seed 0 "$@" 2>&1 | tee -a "logs/$RUN/console.log"
