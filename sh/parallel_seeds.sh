#!/usr/bin/env bash
# Launch independent single-GPU runs while preserving each method's training recipe.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# < 3 )); then
    echo 'Usage: CUDA_VISIBLE_DEVICES=0,1 sh/parallel_seeds.sh DATASET METHOD SEED [SEED ...]' >&2
    exit 2
fi
dataset=$1
method=$2
shift 2
if [[ "$dataset" == foshan && "$method" == seqcoseg ]]; then
    echo 'Use sh/foshan_seqcoseg.sh with two distinct GPUs per run.' >&2
    exit 2
fi
if [[ ! "$dataset" =~ ^(foshan|gcnc)$ || ! "$method" =~ ^[a-z0-9_]+$ ]]; then
    exit 2
fi
if [[ ! -f "configs/$dataset/$method.json" ]]; then
    echo "No recipe for $dataset/$method" >&2
    exit 2
fi
IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to a comma-separated list}"
if (( ${#gpus[@]} < $# )); then
    echo 'Provide a distinct GPU for every seed.' >&2
    exit 2
fi
declare -A seen_gpu seen_seed
for gpu in "${gpus[@]}"; do
    if [[ ! "$gpu" =~ ^[0-9]+$ || -v seen_gpu[$gpu] ]]; then
        echo 'GPU indices must be unique integers.' >&2
        exit 2
    fi
    seen_gpu[$gpu]=1
done
for seed in "$@"; do
    if [[ ! "$seed" =~ ^[0-9]+$ || -v seen_seed[$seed] ]]; then
        echo 'Seeds must be unique integers.' >&2
        exit 2
    fi
    seen_seed[$seed]=1
done
pids=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done' INT TERM EXIT
for seed in "$@"; do
    run_dir="methods/$method/weight/$dataset/seed$seed"
    mkdir -p "$run_dir"
    CUDA_VISIBLE_DEVICES="${gpus[${#pids[@]}]}" \
        "${PYTHON:-python}" train.py --config "configs/$dataset/$method.json" --seed "$seed" \
        --run "seed$seed" >"$run_dir/launch.log" 2>&1 &
    pids+=("$!")
done
exitcode=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then exitcode=1; fi
done
trap - INT TERM EXIT
exit "$exitcode"
