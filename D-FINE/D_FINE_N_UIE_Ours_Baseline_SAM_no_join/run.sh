#!/usr/bin/env bash
set -euo pipefail
root=/T2007001/lyp/Mymodel/D-FINE
cd "$root"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

folder=D_FINE_N_UIE_Ours_Baseline_SAM_no_join
python=/T2007001/lyp/conda_envs/dfine_py310/bin/python
alias_name=$1
dataset=$2
shift 2
name="${folder}_${dataset}"
out="$root/output/$name"
summary="$root/logs/$name/tensorboard"
config="$root/$folder/dfine_hgnetv2_n_$alias_name.yml"
tuning="$root/weights/dfine_n_coco.pth"
sam=()
if [[ -n "${SAM_CHECKPOINT:-}" ]]; then
    sam=(--sam-checkpoint "$SAM_CHECKPOINT")
fi

fail() { echo "$name: $*" >&2; exit 1; }
trap 'echo "$name: execution failed (exit $?)" >&2' ERR
[[ -x "$python" ]] || fail "Missing interpreter: $python"
[[ -f "$config" ]] || fail "Missing config: $config"
mkdir -p "$root/logs"
exec 9>"$root/logs/$name.lock"
flock -n 9 || fail "Another $name process holds the lock"

case "${1:-train}" in
    train)
        [[ $# -eq 0 ]] || fail "Use no argument for new training"
        for dir in "$out" "$summary"; do
            if [[ -e "$dir" ]]; then
                fail "Existing output: $dir. Use --resume with a saved checkpoint"
            fi
        done
        args=(--tuning "$tuning")
        ;;
    --resume)
        [[ $# -le 2 ]] || fail "Usage: --resume [checkpoint]"
        checkpoint=${2:-"$out/last.pth"}
        [[ -f "$checkpoint" ]] || fail "Missing resume checkpoint: $checkpoint"
        [[ "$(realpath -- "$checkpoint")" == "$out/"* ]] || fail "Resume checkpoint must belong to $out"
        args=(--resume "$checkpoint")
        ;;
    --verify)
        [[ $# -eq 1 ]] || fail "Usage: --verify"
        mkdir -p "$root/output"
        scratch=$(mktemp -d "$root/output/$name.verify.XXXXXX")
        args=(--verify --tuning "$tuning" --output-dir "$scratch")
        ;;
    --test-only)
        [[ $# -eq 2 && -f "$2" ]] || fail "Usage: --test-only CHECKPOINT"
        mkdir -p "$root/output"
        scratch=$(mktemp -d "$root/output/$name.eval.XXXXXX")
        args=(--test-only --resume "$2" --output-dir "$scratch")
        ;;
    *)
        fail "Expected --resume [checkpoint], --verify, or --test-only CHECKPOINT"
        ;;
esac

echo "$name: python=$python pid=$$ config=$config"
exec "$python" -m "$folder.train" --config "$config" "${args[@]}" "${sam[@]}"
