#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results
gpu=$1
[[ $gpu =~ ^[01]$ ]]
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* && "$CUDA_VISIBLE_DEVICES" != *$'\n'* ]]
(( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) > 6000 ))
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$PWD/.triton}" OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_ALLOC_CONF=expandable_segments:True
result=$(timeout 150 "${MOSS_PYTHON:-python}" -Bu verify_qk_kernel.py)
echo "$result" > "results/qfusion_kernel$gpu.json"
echo "$result"
