#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p logs results
exec 9>>logs/run.lock  # The lock of run.sh
flock -w 1200 9
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$PWD/.triton}" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
for gpu in 0 1; do
    CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES
    [[ "$CUDA_VISIBLE_DEVICES" == GPU-* && "$CUDA_VISIBLE_DEVICES" != *$'\n'* ]]
    (( $(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo) > 12000 ))
    (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) > 5000 ))
    result=$(timeout 180 "${MOSS_PYTHON:-python}" -Bu verify_stripes.py)
    printf '%s\n' "$result" > "results/verify_stripes_$gpu.json"
    echo "Device $gpu passed"
done
