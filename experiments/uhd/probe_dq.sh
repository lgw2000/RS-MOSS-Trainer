#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p logs results
gpu=$1
tag=$2
[[ "$gpu" =~ ^[01]$ && "$tag" =~ ^[a-z0-9_]+$ && ! -e "results/$tag.json" ]]
exec 9>>logs/run.lock  # The lock of run.sh
flock -w 1200 9
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* && "$CUDA_VISIBLE_DEVICES" != *$'\n'* ]]
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$PWD/.triton}" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
(( $(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo) > 10000 ))
(( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) > 9000 ))
P="${MOSS_PYTHON:-python}"
case "${3:-dq}" in
    dq) "$P" -B -u probe_dq.py "$tag" ;;
    backward) "$P" -B -u probe_backward.py "$tag" ;;
    strip) "$P" -B -u probe_backward.py "$tag" --strip ;;
    *) exit 2 ;;
esac
