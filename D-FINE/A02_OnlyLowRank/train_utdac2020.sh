#!/usr/bin/env bash
set -euo pipefail
cd /T2007001/lyp/Mymodel/D-FINE
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
python=/T2007001/lyp/conda_envs/dfine_py310/bin/python
name=A02_OnlyLowRank_UTDAC2020
out="output/$name"
mkdir -p logs output
exec 9>"logs/$name.lock"
flock -n 9 || { echo "$name already running" >&2; exit 1; }
args=()
case "${1:-train}" in
    train) [[ $# == 0 && ! -e "$out" && ! -e "logs/$name" ]] || { echo "Existing run or invalid arguments" >&2; exit 1; } ;;
    --resume) [[ $# == 1 && -f "$out/last.pth" ]] || { echo "Missing last.pth or invalid arguments" >&2; exit 1; }; args=(--resume "$out/last.pth") ;;
    --test-only) [[ $# == 2 && -f "$2" ]] || { echo "Use --test-only CHECKPOINT" >&2; exit 1; }; args=(--test-only --resume "$2" --output-dir "$(mktemp -d "$out.eval.XXXXXX")") ;;
    *) echo "Use no arguments, --resume or --test-only CHECKPOINT" >&2; exit 2 ;;
esac
exec "$python" -m A02_OnlyLowRank.train A02_OnlyLowRank/config_utdac2020.yml "${args[@]}"
